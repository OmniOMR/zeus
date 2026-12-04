"""Tests for image preprocessing — the step training and inference must share.

The `cnn` encoder flattens image columns into a vector sized for its height, so
an image that comes out even one pixel short does not fail with anything that
names the cause: it fails deep in the network with a shape mismatch. The
`musvit` encoder reads a stave band of a fixed size. These tests pin both shape
contracts so that neither can drift.
"""

import cv2
import numpy as np
import pytest
import torch

from zeus.model.architecture_options import ArchitectureOptions
from zeus.model.preprocess_image import image_aspect_ratio, preprocess_image

HEIGHT = 96

CNN = ArchitectureOptions.from_well_known("solo26")

MUSVIT = ArchitectureOptions(
    name="tiny-musvit", height=32, encoder="musvit", width=128, musvit_model="unused"
)


def an_image(width: int, height: int, channels: int = 1) -> bytes:
    """A PNG of the given size, as encoded bytes."""
    shape = (height, width) if channels == 1 else (height, width, channels)
    pixels = np.random.default_rng(42).integers(0, 255, size=shape, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    return encoded.tobytes()


def preprocess(
    image: bytes, transformations: tuple[str, ...] = (), max_image_width: int | None = 1500
) -> torch.Tensor:
    return preprocess_image(
        image, CNN, transformations=list(transformations), max_image_width=max_image_width
    )


def test_the_cnn_preset_is_the_height_these_tests_assume() -> None:
    assert CNN.height == HEIGHT


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (400, 100),  # narrow: the width limit never binds
        (2000, 100),  # wide: at HEIGHT it would exceed the limit
        (6000, 100),  # very wide: far over the limit
        (100, 400),  # taller than it is wide
        (50, 50),  # tiny
    ],
)
def test_the_height_is_always_exactly_what_was_asked_for(width: int, height: int) -> None:
    """The encoder is sized for this height; nothing may vary it.

    This is the regression that once broke training and evaluation on two
    thirds of the dolores dataset: with the aspect ratio preserved and a width
    limit, the width bound first and the height came out short.
    """
    assert preprocess(an_image(width, height)).shape[1] == HEIGHT


def test_a_wide_image_is_capped_at_the_maximum_width() -> None:
    assert tuple(preprocess(an_image(6000, 100)).shape) == (1, HEIGHT, 1500)


def test_a_narrow_image_keeps_its_aspect_ratio() -> None:
    """Below the cap nothing is squashed: the width follows from the height."""
    result = preprocess(an_image(400, 100))

    assert tuple(result.shape) == (1, HEIGHT, round(400 * HEIGHT / 100))


def test_without_a_cap_the_width_is_whatever_the_aspect_ratio_gives() -> None:
    result = preprocess(an_image(6000, 100), max_image_width=None)

    assert tuple(result.shape) == (1, HEIGHT, round(6000 * HEIGHT / 100))


def test_the_result_is_a_single_channel_float_in_the_unit_range() -> None:
    result = preprocess(an_image(400, 100))

    assert result.dtype == torch.float32
    assert result.shape[0] == 1
    assert float(result.min()) >= 0.0 and float(result.max()) <= 1.0


def test_a_color_image_is_read_as_grayscale() -> None:
    assert preprocess(an_image(400, 100, channels=3)).shape[0] == 1


def midrange_pixel_count(image: torch.Tensor) -> int:
    """How many pixels are neither black nor white."""
    return int(((image > 0.01) & (image < 0.99)).sum())


def test_thresholding_binarizes() -> None:
    """An image that needs no rescaling comes out purely black and white."""
    already_the_right_size = an_image(384, HEIGHT)

    result = preprocess(already_the_right_size, transformations=("threshold:0.5:0.5",))

    assert midrange_pixel_count(result) == 0


def test_thresholding_happens_before_the_rescale() -> None:
    """Worth pinning down, because it means the output is not always binary.

    Transformations run at the source resolution and the antialiased resize
    follows, so downscaling a thresholded image interpolates grays back into
    it. That is the useful order — the threshold is chosen against the scan's
    own contrast, and antialiased strokes suit a CNN better than jagged ones —
    but it does mean `threshold` is not a promise that the tensor is binary.
    """
    downscaled = preprocess(an_image(4000, 1000), transformations=("threshold:0.5:0.5",))

    assert midrange_pixel_count(downscaled) > 0


def test_an_unknown_transformation_is_refused() -> None:
    with pytest.raises(ValueError, match="is unknown"):
        preprocess(an_image(400, 100), transformations=("sharpen:2",))


def test_undecodable_bytes_are_refused() -> None:
    with pytest.raises(ValueError, match="could not be decoded"):
        preprocess(b"not an image")


@pytest.mark.parametrize(("width", "height"), [(400, 100), (6000, 100), (100, 400)])
def test_a_stave_band_is_always_three_channels_of_the_architecture_size(
    width: int, height: int
) -> None:
    """MuSViT reads RGB bands of one fixed size, whatever the aspect ratio."""
    result = preprocess_image(
        an_image(width, height), MUSVIT, transformations=[], max_image_width=1500
    )

    assert tuple(result.shape) == (3, MUSVIT.height, MUSVIT.width)
    assert float(result.min()) >= 0.0 and float(result.max()) <= 1.0


def test_a_grayscale_stave_band_has_three_equal_channels() -> None:
    result = preprocess_image(an_image(400, 100), MUSVIT, transformations=[], max_image_width=None)

    assert torch.equal(result[0], result[1]) and torch.equal(result[1], result[2])


def test_the_aspect_ratio_is_read_from_the_header() -> None:
    assert image_aspect_ratio(an_image(400, 100)) == 4.0
    assert image_aspect_ratio(b"not an image") == 0.0
