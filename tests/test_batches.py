"""Tests for turning samples into padded batches: what the decoder is fed and
what it is scored against."""

import cv2
import numpy as np
import torch

from zeus.model.architecture_options import ArchitectureOptions
from zeus.model.augmentation import ZeusAugmentation
from zeus.model.batches import Collate, ImageDataset, TrainingBatches, inference_batches
from zeus.model.token_map import TokenMap

TOKEN_MAP = TokenMap.with_special_tokens(["measure", "C4", "quarter"])
BOS, EOS, PAD = 0, 1, 2


def an_image(width: int, height: int = 96) -> bytes:
    pixels = np.random.default_rng(width).integers(0, 255, size=(height, width), dtype=np.uint8)
    return cv2.imencode(".png", pixels)[1].tobytes()


def test_decoder_inputs_start_with_bos_and_targets_end_with_eos() -> None:
    """Teacher forcing: the decoder sees each token one step after predicting it."""
    batch = Collate(TOKEN_MAP)([(torch.ones(1, 96, 10), [4, 5, 6]), (torch.ones(1, 96, 20), [4])])

    assert batch.decoder_inputs is not None and batch.targets is not None
    assert batch.decoder_inputs.tolist() == [[BOS, 4, 5, 6], [BOS, 4, PAD, PAD]]
    assert batch.targets.tolist() == [[4, 5, 6, EOS], [4, EOS, PAD, PAD]]


def test_images_are_padded_with_white_to_the_widest() -> None:
    batch = Collate(TOKEN_MAP)([(torch.zeros(1, 96, 10), [4]), (torch.zeros(1, 96, 20), [4])])

    assert tuple(batch.images.shape) == (2, 1, 96, 20)
    assert batch.widths.tolist() == [10, 20]
    assert bool((batch.images[0, :, :, 10:] == 1.0).all())
    assert bool((batch.images[0, :, :, :10] == 0.0).all())


def test_long_sequences_are_cut_to_the_maximum_length() -> None:
    batch = Collate(TOKEN_MAP, max_target_length=3)([(torch.ones(1, 96, 10), [4, 5, 6, 4, 5])])

    assert batch.decoder_inputs is not None and batch.targets is not None
    assert batch.decoder_inputs.tolist() == [[BOS, 4, 5]]
    assert batch.targets.tolist() == [[4, 5, 6]]


def test_without_targets_there_is_nothing_to_teach() -> None:
    batch = Collate(TOKEN_MAP)([(torch.ones(1, 96, 10), None)])

    assert batch.decoder_inputs is None and batch.targets is None


def test_training_batches_cover_every_sample_once_an_epoch() -> None:
    sampler = TrainingBatches(sample_count=10, batch_size=4, seed=1)

    for _ in range(3):
        batches = list(sampler)
        assert [len(batch) for batch in batches] == [4, 4, 2]
        assert sorted(index for batch in batches for index, _ in batch) == list(range(10))


def test_training_batches_are_reproducible_from_the_seed() -> None:
    def two_epochs(seed: int) -> list:
        sampler = TrainingBatches(sample_count=10, batch_size=4, seed=seed)
        return [list(sampler), list(sampler)]

    first, second = two_epochs(1)
    assert two_epochs(1) == [first, second]
    assert first != second
    assert two_epochs(2) != [first, second]


def test_augmentation_depends_on_the_seed_alone() -> None:
    """Whichever DataLoader worker prepares the sample, it comes out the same."""
    dataset = ImageDataset(
        [an_image(200)],
        [[4]],
        ArchitectureOptions.from_well_known("solo26"),
        transformations=[],
        max_image_width=None,
        augmentation=ZeusAugmentation("n:0.5,b:-0.5:0.2"),
    )

    image, _ = dataset[(0, 7)]

    assert torch.equal(image, dataset[(0, 7)][0])
    assert any(not torch.equal(image, dataset[(0, seed)][0]) for seed in range(8, 16))
    assert torch.equal(dataset[0][0], dataset[0][0])


def test_inference_batches_group_images_of_similar_width() -> None:
    images = [an_image(width) for width in (500, 100, 400, 200)]

    assert inference_batches(images, batch_size=2) == [[1, 3], [2, 0]]
