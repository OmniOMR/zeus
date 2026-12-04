import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.shuffled_view import ShuffledView
from ..data.zeus_dataset import ZeusDataset
from ..evaluation.metrics import DEFAULT_METRICS, SER, Metric, compute_metrics
from .architecture_options import ArchitectureOptions
from .augmentation import ZeusAugmentation
from .batches import Batch, Collate, ImageDataset, TrainingBatches, inference_batches
from .early_stopping import EarlyStopping, is_evaluation_tick, snapshots_to_collect
from .inference_options import InferenceOptions
from .model_options import ModelOptions
from .network import ZeusNetwork, build_network
from .network.vit_weight_names import canonical_state_dict, state_dict_for
from .schedule import backbone_learning_rate_at, learning_rate_at, trains_backbone
from .token_map import TokenMap
from .training_options import TrainingOptions
from .zeus1_snapshot import refuse_zeus1_snapshot

WEIGHTS_FILE = "weights.pt"
"""The network's state dict, inside a snapshot folder."""

MAX_GRADIENT_NORM = 1.0
"""Gradients are clipped to this norm at every training step."""


def default_device() -> torch.device:
    """The first GPU if there is one, the CPU otherwise."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_early_stopping_record(file_path: Path, early_stopping: EarlyStopping, dataset_name: str):
    """Writes how early stopping stands, rewritten after every epoch so that a
    run killed partway still says which of its snapshots is the best."""
    with open(file_path, "w") as file:
        yaml.dump(
            {
                "dataset": dataset_name,
                "metric": SER.name,
                "patience": early_stopping.patience,
                "best_epoch": early_stopping.best_epoch,
                "best_value": early_stopping.best_ser,
                "history": early_stopping.history,
            },
            file,
            sort_keys=False,
        )


class Zeus:
    """
    The Zeus model - weigths and architecture.
    Can be trained or used for inference.
    """

    def __init__(
        self,
        architecture_options: ArchitectureOptions,
        token_map: TokenMap,
        model_options: ModelOptions | None = None,
        device: torch.device | str | None = None,
        hf_token: str | None = None,
    ):
        """Creates a fresh, initialized and untrained model instance.

        A `musvit` architecture without a `vit_config` downloads its pre-trained
        backbone from Hugging Face, which for the gated MuSViT models needs a
        token, given as `hf_token` or in the `HF_TOKEN` environment variable.

        :param device: Where the model runs. Defaults to the first GPU if there
            is one, the CPU otherwise.
        """
        network, architecture_options = build_network(
            architecture_options=architecture_options,
            token_map=token_map,
            hf_token=hf_token,
        )

        self.architecture_options = architecture_options
        """Defines concrete sizes, dimensions, and layer counts"""

        self.token_map = token_map
        """Defines the mapping between model outputs and LMX tokens"""

        self.model_options = model_options if model_options is not None else ModelOptions()
        """Says what this model reads, as opposed to how it computes"""

        self.device = torch.device(device) if device is not None else default_device()
        """The device the network lives on"""

        self.network: ZeusNetwork = network.to(self.device)
        """The torch module holding all the weights"""

    def materialize_weights(self):
        """Does nothing; kept for code written against Zeus 1.

        Keras built a layer's weights lazily, so a Zeus 1 model had to run one
        dummy inference before its weights could be saved or loaded. A torch
        module has all its weights from the moment it is constructed.
        """

    @staticmethod
    def load(model_folder_path: Path, device: torch.device | str | None = None) -> "Zeus":
        """Loads a model from its folder.

        :raises Zeus1SnapshotError: When the snapshot was written by Zeus 1,
            which Zeus 2 cannot load. The message says how to keep using it.
        """
        if not model_folder_path.is_dir():
            raise FileNotFoundError(f"There is no model snapshot at {model_folder_path}")
        refuse_zeus1_snapshot(model_folder_path)

        architecture_options = ArchitectureOptions.from_model_folder(model_folder_path)
        if architecture_options.encoder == "musvit" and architecture_options.vit_config is None:
            raise ValueError(
                f"The snapshot {model_folder_path} has no vit_config in its architecture "
                + "options, so its backbone cannot be built."
            )
        zeus = Zeus(
            architecture_options=architecture_options,
            token_map=TokenMap.load_from_model_folder(model_folder_path),
            model_options=ModelOptions.from_model_folder(model_folder_path),
            device=device,
        )

        zeus.load_weights(model_folder_path)

        print("[Zeus]: Loaded model", model_folder_path)

        return zeus

    def load_weights(self, model_folder_path: Path):
        """Replaces this model's weights with those stored in a snapshot folder.

        The snapshot's architecture and token map are not read; they must be
        the ones this model already has.
        """
        state_dict = torch.load(
            model_folder_path / WEIGHTS_FILE, map_location=self.device, weights_only=True
        )
        self.load_state_dict(state_dict)

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]):
        """Replaces this model's weights with the given ones, strictly.

        The backbone's weights may be named as either transformers 4 or 5 names
        them, and are renamed to what the installed version expects.
        """
        installed_keys = list(self.network.state_dict().keys())
        self.network.load_state_dict(state_dict_for(state_dict, installed_keys))

    def snapshot_version(self, snapshot_name: str) -> str | None:
        """Compose the announced version of one snapshot of a training run.

        During training `musibot_model_version` holds the run's stamp — the
        moment training started — and each snapshot it produces appends its own
        name to that, so `e40` and `e50` of one run are distinguishable to
        Musibot. Returns None when the run has no stamp, which is what leaves
        the loader falling back to the snapshot folder's name.
        """
        run_stamp = self.model_options.musibot_model_version
        if run_stamp is None:
            return None
        return f"{run_stamp}-{snapshot_name}"

    def store(
        self,
        model_folder_path: Path,
        overwrite: bool = False,
        musibot_model_version: str | None = None,
    ):
        """Stores the model weights and parameters into a folder

        :param musibot_model_version: Written into the snapshot in place of the
            version currently held, without changing this model's own. Training
            uses it to give each epoch's snapshot a version of its own while
            keeping one run-wide stamp in hand for the next.
        """
        if model_folder_path.exists():
            if overwrite:
                shutil.rmtree(model_folder_path)
            else:
                raise Exception("Cannot store model, folder already exists.")

        # create the target folder
        model_folder_path.mkdir(parents=True, exist_ok=True)

        # Model weights, on the CPU so that the snapshot loads on any device,
        # and the backbone's named as transformers 4 names them, so that it
        # loads under any version of transformers.
        state_dict = {key: value.cpu() for key, value in self.network.state_dict().items()}
        torch.save(canonical_state_dict(state_dict), model_folder_path / WEIGHTS_FILE)

        # architecture options
        self.architecture_options.write_to_model_folder(model_folder_path)

        # model options
        model_options = self.model_options
        if musibot_model_version is not None:
            model_options = replace(model_options, musibot_model_version=musibot_model_version)
        model_options.write_to_model_folder(model_folder_path)

        # token map
        self.token_map.write_to_model_folder(model_folder_path)

        print("[Zeus]: Stored model", model_folder_path)

    def train(
        self,
        shuffled_train_dataset: ShuffledView,
        dev_datasets: list[ZeusDataset],
        test_datasets: list[ZeusDataset],
        training_options: TrainingOptions,
        inference_options_for_evaluation: InferenceOptions,
        logdir_path: Path,
        metrics: list[Metric] | None = None,
        early_stopping_dataset: ZeusDataset | None = None,
    ):
        """
        Runs a training procedure on the model and dumps all the intermediate
        and final results into the output logdir. It also stores the final
        model weights.

        Training runs in one of two regimes. With `training_options.epochs`
        set it runs for that many epochs and ends with a `final` snapshot.
        With `training_options.early_stopping_patience` set it runs until SER
        on `early_stopping_dataset` stops improving, and ends with an `ebest`
        snapshot of the best epoch, whose weights the model is left holding.

        :param shuffled_train_dataset: The dataset that should be used for training,
            wrapped in a shuffled view.
        :param training_options: Parameters of the training process.
        :param metrics: Which metrics the periodic evaluations report, both
            into the logdir and into tensorboard. Defaults to SER alone.
        :param logdir_path: Path to the directory where TensorBoard output
            will be logged as well as evaluation results and intermediate
            and final weights of the model.
        :param early_stopping_dataset: The dataset SER is measured on after
            every epoch to decide when to stop. Required exactly when the
            training options ask for early stopping. It may or may not be
            one of the dev datasets.
        """
        if training_options.is_early_stopping != (early_stopping_dataset is not None):
            raise ValueError(
                "An early stopping dataset is required exactly when "
                + "the training options set an early stopping patience."
            )

        # Deferred, because it imports the tensorboard package, which only
        # training needs.
        from torch.utils.tensorboard import SummaryWriter

        logdir_path.mkdir(parents=True, exist_ok=True)

        # store training options in the logdir
        training_options.write_to_yaml_file(logdir_path / "training_options.yaml")

        metrics = metrics if metrics is not None else DEFAULT_METRICS
        train_loader = self._training_loader(shuffled_train_dataset, training_options)
        optimizer = self._optimizer(training_options)
        criterion = nn.CrossEntropyLoss(
            ignore_index=self.token_map.padding_token_index,
            label_smoothing=training_options.label_smoothing,
        )
        writer = SummaryWriter(str(logdir_path / "train"))
        backbone = self.network.backbone

        early_stopping: EarlyStopping | None = None
        if training_options.early_stopping_patience is not None:
            early_stopping = EarlyStopping(training_options.early_stopping_patience)

        def snapshot_path(snapshot_name: str) -> Path:
            return logdir_path / "snapshots" / f"{snapshot_name}.model"

        # epochs whose snapshots currently exist, for the early stopping
        # garbage collection to choose from
        stored_epochs: set[int] = set()

        # What Zeus 1 users read TensorFlow's logs for: whether the GPU is used.
        device_name = (
            torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        )
        print(f"[Zeus]: Training on {self.device} ({device_name}).")

        epoch_number = 0
        while training_options.epochs is None or epoch_number < training_options.epochs:
            epoch_number += 1
            epoch_started_at = time.time()

            # === train one epoch ===

            learning_rate = learning_rate_at(epoch_number, training_options)
            optimizer.param_groups[0]["lr"] = learning_rate
            if backbone is not None:
                trains = trains_backbone(epoch_number, training_options)
                if trains != backbone.trainable:
                    print(
                        f"[Zeus]: {'Unfreezing' if trains else 'Freezing'} "
                        + f"the backbone in epoch {epoch_number}."
                    )
                backbone.set_trainable(trains)
                # Every epoch, since evaluation sets it from its own options.
                backbone.bf16 = training_options.bf16

            self.network.train()
            loss_sum = torch.zeros((), device=self.device)
            token_count = torch.zeros((), dtype=torch.long, device=self.device)
            steps = len(train_loader)
            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch_number}",
                unit="batch",
                leave=False,
                dynamic_ncols=True,
            )
            for step, batch in enumerate(progress):
                if backbone is not None:
                    # Set at every step, so that the warmup rises smoothly.
                    optimizer.param_groups[1]["lr"] = backbone_learning_rate_at(
                        epoch_number, training_options, (step + 1) / steps
                    )
                images, decoder_inputs, targets = self._to_device(batch)
                assert decoder_inputs is not None and targets is not None

                optimizer.zero_grad()
                logits = self.network(images, batch.widths, decoder_inputs)
                loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), MAX_GRADIENT_NORM)
                optimizer.step()

                # Accumulated on the device, so that the CPU does not wait for
                # the GPU after every batch.
                tokens = (targets != self.token_map.padding_token_index).sum()
                loss_sum += loss.detach() * tokens
                token_count += tokens
            progress.close()

            train_loss = loss_sum.item() / max(1, int(token_count))
            writer.add_scalar("epoch_loss", train_loss, epoch_number)
            writer.add_scalar("epoch_learning_rate", learning_rate, epoch_number)
            if backbone is not None:
                writer.add_scalar(
                    "epoch_backbone_learning_rate", optimizer.param_groups[1]["lr"], epoch_number
                )
            print(
                f"[Zeus]: Epoch {epoch_number}: loss {train_loss:.4f}, "
                + f"learning rate {learning_rate:.2e}, {time.time() - epoch_started_at:.0f}s"
            )

            # === evaluate and store ===

            is_last_fixed_epoch = epoch_number == training_options.epochs
            is_tick = is_last_fixed_epoch or is_evaluation_tick(
                epoch_number,
                training_options.evaluation_from,
                training_options.evaluation_each,
            )

            # Under early stopping any epoch may turn out to be the best,
            # so every one is stored and the surplus collected below.
            if is_tick or early_stopping is not None:
                self.store(
                    snapshot_path(f"e{epoch_number}"),
                    musibot_model_version=self.snapshot_version(f"e{epoch_number}"),
                )
                stored_epochs.add(epoch_number)

            if early_stopping is not None:
                assert early_stopping_dataset is not None
                _, computed = self.evaluate(
                    dataset=early_stopping_dataset,
                    inference_options=inference_options_for_evaluation,
                    with_progress_bar=False,
                    metrics=[SER],
                )
                ser = computed[SER.name]
                writer.add_scalar(f"epoch_early_stopping_{SER.name}", ser, epoch_number)
                improved = early_stopping.observe(epoch_number, ser)
                print(
                    f"[Zeus]: Early stopping {SER.name} of epoch {epoch_number}: "
                    + f"{ser:.4f}"
                    + (" (new minimum)" if improved else "")
                    + f", best is epoch {early_stopping.best_epoch}."
                )
                write_early_stopping_record(
                    logdir_path / "early_stopping.yaml",
                    early_stopping,
                    early_stopping_dataset.name,
                )

            if is_tick:
                datasets_for_evaluation = dev_datasets
                if is_last_fixed_epoch:
                    datasets_for_evaluation = dev_datasets + test_datasets

                for dataset in datasets_for_evaluation:
                    # run evaluation and write predictions and metrics to logdir
                    evaluation_name = f"e{epoch_number}-{dataset.name}"
                    print("[Zeus]: Running evaluation", evaluation_name, "...")
                    _, computed = self.evaluate(
                        dataset=dataset,
                        inference_options=inference_options_for_evaluation,
                        with_progress_bar=False,
                        metrics=metrics,
                        write_predictions_to=logdir_path / "evaluation" / f"{evaluation_name}.lmx",
                        write_metrics_to=logdir_path / "evaluation" / f"{evaluation_name}.yaml",
                    )
                    # and write metrics to tensorboard
                    for metric_name, value in computed.items():
                        writer.add_scalar(
                            f"epoch_{dataset.name}_{metric_name}", value, epoch_number
                        )
                        print(f"[Zeus]: {evaluation_name} {metric_name}: {value:.3f}")

                print(f"[Zeus]: Evaluation of epoch {epoch_number} done.")

            writer.flush()

            if early_stopping is not None:
                for collected in snapshots_to_collect(
                    stored_epochs,
                    epoch_number,
                    early_stopping,
                    training_options.evaluation_from,
                    training_options.evaluation_each,
                ):
                    shutil.rmtree(snapshot_path(f"e{collected}"))
                    stored_epochs.discard(collected)

                if early_stopping.should_stop(epoch_number):
                    print(
                        f"[Zeus]: No new minimum for {early_stopping.patience} "
                        + f"epochs, stopping after epoch {epoch_number}."
                    )
                    break

        writer.close()

        if early_stopping is None:
            # store the final weights
            self.store(
                snapshot_path("final"),
                musibot_model_version=self.snapshot_version("final"),
            )
            return

        # Return to the best epoch, so that both the stored snapshot and the
        # model left in hand are the result of the run, not its overshoot.
        best_epoch = early_stopping.best_epoch
        assert best_epoch is not None
        self.load_weights(snapshot_path(f"e{best_epoch}"))
        print(f"[Zeus]: Restored the best epoch, {best_epoch}.")
        self.store(
            snapshot_path("ebest"),
            musibot_model_version=self.snapshot_version("ebest"),
        )

        for dataset in dev_datasets + test_datasets:
            evaluation_name = f"ebest-{dataset.name}"
            print("[Zeus]: Running evaluation", evaluation_name, "...")
            self.evaluate(
                dataset=dataset,
                inference_options=inference_options_for_evaluation,
                with_progress_bar=False,
                metrics=metrics,
                write_predictions_to=logdir_path / "evaluation" / f"{evaluation_name}.lmx",
                write_metrics_to=logdir_path / "evaluation" / f"{evaluation_name}.yaml",
            )

    def _training_loader(
        self, shuffled_train_dataset: ShuffledView, training_options: TrainingOptions
    ) -> DataLoader:
        """The training batches: shuffled every epoch, augmented, with gold
        transcriptions cut to the maximum training length."""
        samples = list(shuffled_train_dataset.iter_shuffled_samples())
        # Fine-tuning data may hold tokens the model has never seen, which are
        # then encoded as `<unk>`; a new model's map is built from this very
        # data, so an unknown token there is a bug.
        allow_unknown_tokens = training_options.is_finetuning
        augmentation = (
            ZeusAugmentation(
                training_options.augmentations,
                keep_width=self.architecture_options.encoder == "musvit",
            )
            if training_options.augmentations
            else None
        )
        dataset = ImageDataset(
            images=[sample.image for sample in samples],
            targets=[
                self.token_map.lmx_to_indices(sample.lmx, allow_unknown_tokens)
                for sample in samples
            ],
            architecture_options=self.architecture_options,
            transformations=[],
            max_image_width=training_options.max_image_width,
            augmentation=augmentation,
        )
        workers = training_options.data_workers
        return DataLoader(
            dataset,
            batch_sampler=TrainingBatches(
                len(dataset), training_options.batch_size, training_options.seed
            ),
            collate_fn=Collate(self.token_map, training_options.max_training_length),
            num_workers=workers,
            # Workers live across epochs instead of being re-forked, with the
            # whole dataset, for every one.
            persistent_workers=workers > 0,
            pin_memory=self.device.type == "cuda",
        )

    def _optimizer(self, training_options: TrainingOptions) -> torch.optim.Optimizer:
        """Adam, with the backbone of the `musvit` encoder in a parameter group
        of its own and its own learning rate.

        The backbone's group exists from the start, frozen or not, so that the
        optimizer keeps one layout throughout; frozen weights get no
        gradients, and the optimizer skips them.
        """
        backbone = self.network.backbone
        backbone_ids = {id(p) for p in backbone.parameters()} if backbone is not None else set()
        parameter_groups: list[dict[str, Any]] = [
            {"params": [p for p in self.network.parameters() if id(p) not in backbone_ids]}
        ]
        if backbone is not None:
            parameter_groups.append({"params": backbone.trainable_parameters(), "lr": 0.0})
        return torch.optim.Adam(
            parameter_groups,
            lr=training_options.learning_rate,
            eps=1e-7,
            fused=self.device.type == "cuda",
        )

    def _to_device(
        self, batch: Batch
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Moves a batch's tensors to the device; the widths stay on the CPU."""

        def move(tensor: torch.Tensor | None) -> torch.Tensor | None:
            return tensor.to(self.device, non_blocking=True) if tensor is not None else None

        images = batch.images.to(self.device, non_blocking=True)
        return images, move(batch.decoder_inputs), move(batch.targets)

    def _predict_images(
        self,
        images: list[bytes],
        inference_options: InferenceOptions,
        with_progress_bar: bool,
    ) -> list[str]:
        """The forward pass shared by `evaluate` and `predict`: one LMX string
        per image, in the order of the images."""
        if len(images) == 0:
            return []

        dataset = ImageDataset(
            images=images,
            targets=None,
            architecture_options=self.architecture_options,
            transformations=inference_options.transformations,
            max_image_width=inference_options.max_image_width,
        )
        batches = inference_batches(images, inference_options.batch_size)
        loader = DataLoader(
            dataset,
            batch_sampler=batches,
            collate_fn=Collate(self.token_map),
            pin_memory=self.device.type == "cuda",
        )

        backbone = self.network.backbone
        if backbone is not None:
            backbone.bf16 = inference_options.bf16

        self.network.eval()
        predictions: list[str | None] = [None] * len(images)
        for indices, batch in zip(
            batches,
            tqdm(loader, unit="batch", disable=not with_progress_bar, dynamic_ncols=True),
            strict=True,
        ):
            generated = self.network.generate(
                batch.images.to(self.device, non_blocking=True),
                batch.widths,
                inference_options.max_prediction_length,
            )
            for index, tokens in zip(indices, generated.cpu().tolist(), strict=True):
                predictions[index] = self.token_map.indices_to_lmx(tokens)

        assert all(prediction is not None for prediction in predictions)
        return [prediction for prediction in predictions if prediction is not None]

    def evaluate(
        self,
        dataset: ZeusDataset,
        inference_options: InferenceOptions,
        with_progress_bar: bool,
        metrics: list[Metric] | None = None,
        write_predictions_to: Path | None = None,
        write_metrics_to: Path | None = None,
    ) -> tuple[list[str], dict[str, float]]:
        """
        Evaluate model on a given dataset.

        Returns LMX predictions (concatenated tokens) for all samples
        in the given dataset and then a dictionary of computed metrics
        on those predictions.

        It can also write both predictions and metrics to files if
        their paths are provided.

        :param metrics: Which metrics to compute, from `zeus.evaluation`.
            Defaults to SER alone.
        """
        metrics = metrics if metrics is not None else DEFAULT_METRICS

        # run model inference
        predicted_lmx_samples = self._predict_images(
            images=[sample.image for sample in dataset.samples],
            inference_options=inference_options,
            with_progress_bar=with_progress_bar,
        )

        # compute metrics
        gold_lmx_samples = [sample.lmx for sample in dataset.samples]

        if with_progress_bar:
            print("Computing metrics...")

        computed_metrics = compute_metrics(metrics, gold_lmx_samples, predicted_lmx_samples)

        if with_progress_bar:
            print("Done. Metrics:", computed_metrics)

        # write predictions to file
        if write_predictions_to is not None:
            write_predictions_to.parent.mkdir(parents=True, exist_ok=True)
            write_predictions_to.write_text("\n".join(predicted_lmx_samples))

        # write metrics to file
        if write_metrics_to is not None:
            write_metrics_to.parent.mkdir(parents=True, exist_ok=True)
            write_metrics_to.write_text(
                "\n".join([f"{metric}: {value:.3f}" for metric, value in computed_metrics.items()])
            )

        return (predicted_lmx_samples, computed_metrics)

    def predict(
        self,
        images: list[bytes],
        inference_options: InferenceOptions,
        with_progress_bar: bool = False,
    ) -> list[str]:
        """Read music notation off the given images.

        This is inference proper: images in, transcriptions out, with no gold
        data anywhere. `evaluate` is the same forward pass with a dataset and a
        score attached; this is what you want when you have a scan and a
        question.

        The images are processed in batches of `inference_options.batch_size`,
        which is what makes this much faster than one call per image — a batch
        fills a single forward pass.

        :param images: Encoded image files, PNG or JPEG, one per staff or
            grandstaff. Each should be a single system: Zeus reads one staff at
            a time and will transcribe a whole page as if it were one.
        :param inference_options: Batch size, image transformations, and the
            limits on predicted length and image width.
        :param with_progress_bar: Show a progress bar over the batches.
        :returns: One LMX string per image, in the order the images were given.
            Use `zeus.musicxml.lmx_to_musicxml` to turn one into MusicXML.
        """
        predictions = self._predict_images(images, inference_options, with_progress_bar)

        assert len(predictions) == len(images), (
            f"The model returned {len(predictions)} predictions for {len(images)} images; "
            "the caller matches them up by position, so this must not happen."
        )

        return predictions
