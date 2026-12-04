"""Rendering training data as the model actually receives it.

The point is to see what augmentation and preprocessing did — not what is on
disk, but what comes out of the input pipeline one step before the encoder. So
the images written here are the model's own input tensors, encoded back to PNG.
"""

import html
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from ..data.shuffled_view import ShuffledView
from ..model.architecture_options import ArchitectureOptions
from ..model.augmentation import ZeusAugmentation
from ..model.batches import Collate, ImageDataset, TrainingBatches
from ..model.token_map import TokenMap
from ..model.training_options import TrainingOptions


def visualize_training_data(
    shuffled_train_dataset: ShuffledView,
    architecture_options: ArchitectureOptions,
    token_map: TokenMap,
    training_options: TrainingOptions,
    output_folder_path: Path,
    sample_count: int = 100,
) -> None:
    """Write images and an index.html showing what training will feed the model.

    No trained model is involved, and none is needed: what the input pipeline
    produces depends on the architecture's image height, the token map and the
    training options, not on any weights.

    :param shuffled_train_dataset: The training data, in the order training
        would see it.
    :param architecture_options: Used for the image height to normalize to.
    :param token_map: Used to encode LMX and to decode it back for display, so
        that what is shown is what the model is actually told.
    :param training_options: Batch size, augmentations, seed — the settings
        whose effect this is meant to reveal.
    :param output_folder_path: Written to, and created if missing.
    :param sample_count: Stop after this many samples.
    """
    samples = list(shuffled_train_dataset.iter_shuffled_samples())
    dataset = ImageDataset(
        images=[sample.image for sample in samples],
        targets=[token_map.lmx_to_indices(sample.lmx) for sample in samples],
        architecture_options=architecture_options,
        transformations=[],
        max_image_width=training_options.max_image_width,
        augmentation=(
            ZeusAugmentation(
                training_options.augmentations,
                keep_width=architecture_options.encoder == "musvit",
            )
            if training_options.augmentations
            else None
        ),
    )
    loader = DataLoader(
        dataset,
        batch_sampler=TrainingBatches(
            len(dataset), training_options.batch_size, training_options.seed
        ),
        collate_fn=Collate(token_map, training_options.max_training_length),
    )

    print("There are", len(loader), "batches in the dataset")

    output_folder_path.mkdir(parents=True, exist_ok=True)
    images_folder_path = output_folder_path / "images"
    images_folder_path.mkdir(exist_ok=True)
    html_file_path = output_folder_path / "index.html"

    document = f"<html><body><h1>{html.escape(shuffled_train_dataset.dataset.name)}</h1>"
    sample_index = 0

    for batch_index, batch in enumerate(loader):
        assert batch.targets is not None
        document += f"<h2>Batch {batch_index}</h2>"

        for i in range(batch.images.shape[0]):
            # Cut back to the image's own width, without the batch padding.
            image = batch.images[i, :, :, : int(batch.widths[i])]
            pixels = (image * 255).round().byte().permute(1, 2, 0).numpy()
            Image.fromarray(np.squeeze(pixels, axis=2) if pixels.shape[2] == 1 else pixels).save(
                images_folder_path / f"{sample_index}.png"
            )

            lmx = token_map.indices_to_lmx(batch.targets[i].tolist())

            document += "<div>"
            document += f'<img src="images/{sample_index}.png">'
            # Escaped because `<unk>` is a real token and survives decoding:
            # written raw, a browser reads it as an unknown tag and shows
            # nothing, hiding exactly the token worth noticing.
            document += f"<p>LMX: <code>{html.escape(lmx)}</code></p>"
            document += "</div>"

            sample_index += 1
            if sample_index >= sample_count:
                break

        if sample_index >= sample_count:
            break

    document += "</body></html>"
    html_file_path.write_text(document)

    print("Visualisation has been written to", output_folder_path)
