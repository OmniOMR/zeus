"""Turning samples into batches of tensors, for training and for inference.

Images are kept encoded until a batch needs them, which is what keeps a whole
dataset in memory affordable, and are decoded and preprocessed by the
DataLoader — in its worker processes, when there are any.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from .architecture_options import ArchitectureOptions
from .augmentation import ZeusAugmentation
from .preprocess_image import image_aspect_ratio, preprocess_image
from .token_map import TokenMap


@dataclass
class Batch:
    """One batch, as the network consumes it."""

    images: torch.Tensor
    """(B, C, H, W) images, padded with white to the widest of the batch."""

    widths: torch.Tensor
    """(B,) unpadded image widths, on the CPU, where sequence packing needs them."""

    decoder_inputs: torch.Tensor | None
    """(B, L) teacher-forcing inputs `[BOS, t_1, ..., t_n]`, padded; None
    when there is no gold transcription."""

    targets: torch.Tensor | None
    """(B, L) training targets `[t_1, ..., t_n, EOS]`, padded; None when there
    is no gold transcription."""

    def pin_memory(self) -> "Batch":
        """Called by the DataLoader with `pin_memory=True`, so that the copy to
        the GPU can be asynchronous."""
        self.images = self.images.pin_memory()
        if self.decoder_inputs is not None:
            self.decoder_inputs = self.decoder_inputs.pin_memory()
        if self.targets is not None:
            self.targets = self.targets.pin_memory()
        return self


class ImageDataset(Dataset):
    """Encoded images, and optionally their token indices.

    An item is requested either by its index, giving the image as it is, or
    as an `(index, seed)` pair, giving it augmented with that seed — which is
    what `TrainingBatches` asks for. The seed makes the augmentation of a
    sample independent of which DataLoader worker happens to prepare it.
    """

    def __init__(
        self,
        images: list[bytes],
        targets: list[list[int]] | None,
        architecture_options: ArchitectureOptions,
        transformations: list[str],
        max_image_width: int | None,
        augmentation: ZeusAugmentation | None = None,
    ):
        assert targets is None or len(targets) == len(images)
        self.images = images
        self.targets = targets
        self.architecture_options = architecture_options
        self.transformations = transformations
        self.max_image_width = max_image_width
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, item: int | tuple[int, int]) -> tuple[torch.Tensor, list[int] | None]:
        index, seed = item if isinstance(item, tuple) else (item, None)
        try:
            image = preprocess_image(
                self.images[index],
                architecture_options=self.architecture_options,
                transformations=self.transformations,
                max_image_width=self.max_image_width,
            )
        except ValueError as error:
            raise ValueError(f"Sample {index}: {error}") from error

        # The very last step before the model, so that pixel amounts in the
        # augmentation refer to the model's input.
        if self.augmentation is not None and seed is not None:
            image = self.augmentation(image, torch.Generator().manual_seed(seed))

        target = self.targets[index] if self.targets is not None else None
        return image, target


class Collate:
    """Pads images with white and token sequences with the padding token."""

    def __init__(self, token_map: TokenMap, max_target_length: int | None = None):
        self.token_map = token_map
        self.max_target_length = max_target_length
        """Cut training sequences, EOS included, to this many tokens."""

    def __call__(self, items: list[tuple[torch.Tensor, list[int] | None]]) -> Batch:
        images = [image for image, _ in items]
        widths = torch.tensor([image.shape[-1] for image in images], dtype=torch.long)
        widest = int(widths.max())
        padded = torch.stack(
            [F.pad(image, (0, widest - image.shape[-1]), value=1.0) for image in images]
        )

        targets = [target for _, target in items]
        if any(target is None for target in targets):
            return Batch(images=padded, widths=widths, decoder_inputs=None, targets=None)

        bos = self.token_map.bos_token_index
        eos = self.token_map.eos_token_index
        pad = self.token_map.padding_token_index
        sequences = [([bos, *target], [*target, eos]) for target in targets if target is not None]
        if self.max_target_length is not None:
            sequences = [
                (inputs[: self.max_target_length], labels[: self.max_target_length])
                for inputs, labels in sequences
            ]
        length = max(len(labels) for _, labels in sequences)
        decoder_inputs = torch.full((len(sequences), length), pad, dtype=torch.long)
        labels_tensor = torch.full((len(sequences), length), pad, dtype=torch.long)
        for row, (inputs, labels) in enumerate(sequences):
            decoder_inputs[row, : len(inputs)] = torch.tensor(inputs, dtype=torch.long)
            labels_tensor[row, : len(labels)] = torch.tensor(labels, dtype=torch.long)

        return Batch(
            images=padded, widths=widths, decoder_inputs=decoder_inputs, targets=labels_tensor
        )


class TrainingBatches(Sampler[list[tuple[int, int]]]):
    """Random batches of `(index, augmentation seed)` pairs, reshuffled every
    epoch from one generator seeded once, so that a run is reproducible from
    its seed alone, whatever the number of DataLoader workers."""

    def __init__(self, sample_count: int, batch_size: int, seed: int):
        self.sample_count = sample_count
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        permutation = torch.randperm(self.sample_count, generator=self.generator).tolist()
        seeds = torch.randint(2**62, (self.sample_count,), generator=self.generator).tolist()
        for start in range(0, self.sample_count, self.batch_size):
            batch = permutation[start : start + self.batch_size]
            yield [(index, seeds[index]) for index in batch]

    def __len__(self) -> int:
        return math.ceil(self.sample_count / self.batch_size)


def inference_batches(images: list[bytes], batch_size: int) -> list[list[int]]:
    """Batches of image indices for inference, of images of similar width.

    The decoder runs for as long as the longest transcription of a batch, and
    a wide staff tends to hold a long one, so ordering by width spends fewer
    steps on padding, in the decoder and in the encoder alike. The caller puts
    predictions back in the order of the images.
    """
    order = sorted(range(len(images)), key=lambda index: image_aspect_ratio(images[index]))
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]
