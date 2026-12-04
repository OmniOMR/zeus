"""Turning an encoded image into the tensor the encoder expects.

This is the one step that training, evaluation and inference must agree on
exactly. A model trained on images normalized one way and fed images
normalized another way does not fail — it just predicts badly, which is the
kind of bug that takes a week to find. So there is one implementation of it,
here, and every path calls it.

The two encoders read differently prepared images:

- `cnn` reads a single-channel grayscale image of exactly the architecture's
  height, whose width follows from the aspect ratio, capped by squashing.
  Decoded and rescaled with OpenCV (`INTER_AREA`).
- `musvit` reads a three-channel stave band of exactly the architecture's
  height and width, whatever the aspect ratio. Decoded and rescaled with PIL
  (its default bicubic resampling), as MuSViT's own documentation does.

Both are the preprocessing of the MuSViT comparison harness, to the pixel, so
that its checkpoints imported with `zeus import` see what they were trained on.
"""

import io

import cv2
import numpy as np
import torch
from PIL import Image

from .architecture_options import ArchitectureOptions


def preprocess_image(
    image_bytes: bytes,
    architecture_options: ArchitectureOptions,
    transformations: list[str],
    max_image_width: int | None,
) -> torch.Tensor:
    """Decode one encoded image and normalize it for the encoder.

    :param image_bytes: The image file's bytes. PNG and JPEG both work.
    :param architecture_options: Which encoder the image is for, and the
        height (and for `musvit` the width) it must have.
    :param transformations: Transformations to apply before scaling, such as
        `threshold:0.3:0.7` to binarize a grayscale scan. Empty for training,
        where augmentation happens separately and afterwards.
    :param max_image_width: For the `cnn` encoder, the width beyond which a
        height-normalized image is squashed horizontally, trading resolution
        for a bounded tensor. `None` leaves the width unbounded. The `musvit`
        encoder has a fixed width and ignores this.
    :returns: A `[channels, height, width]` float tensor with values in
        `[0, 1]`, white being 1 — one channel for `cnn`, three for `musvit`.
    :raises ValueError: When the bytes are not a decodable image.
    """
    if architecture_options.encoder == "musvit":
        assert architecture_options.width is not None
        return preprocess_stave_band(
            image_bytes,
            height=architecture_options.height,
            width=architecture_options.width,
            transformations=transformations,
        )
    return preprocess_grayscale_image(
        image_bytes,
        height=architecture_options.height,
        transformations=transformations,
        max_image_width=max_image_width,
    )


def preprocess_grayscale_image(
    image_bytes: bytes,
    height: int,
    transformations: list[str],
    max_image_width: int | None,
) -> torch.Tensor:
    """The `cnn` encoder's input: a `[1, height, width]` grayscale image."""
    decoded = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise ValueError("The image could not be decoded.")

    image: np.ndarray = decoded
    if transformations:
        image = apply_transformations(decoded.astype(np.float32) / 255.0, transformations)

    # The height is non-negotiable: the encoder's flattening of columns is
    # sized for it, and an image even one pixel short fails deep inside the
    # network with an unreadable shape mismatch rather than anything that
    # names the cause. So the height is set exactly and only the width gives.
    #
    # Aspect ratio, exact height and a bounded width cannot all three hold,
    # and aspect ratio is the one to give up. Vertical resolution is where
    # pitch lives — the reader is measuring which line or space a notehead
    # sits on — while horizontal compression only crowds the notes together,
    # which a left-to-right recurrent reader tolerates well.
    original_height, original_width = image.shape
    width = round(original_width * height / original_height)
    if max_image_width is not None:
        width = min(width, max_image_width)
    # At least one pixel wide, so that a degenerate input cannot produce an
    # empty tensor that fails somewhere less obvious.
    width = max(width, 1)

    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float()
    if resized.dtype == np.uint8:
        tensor = tensor / 255.0
    return tensor.unsqueeze(0)


def preprocess_stave_band(
    image_bytes: bytes,
    height: int,
    width: int,
    transformations: list[str],
) -> torch.Tensor:
    """The `musvit` encoder's input: a `[3, height, width]` RGB stave band."""
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except OSError as error:
        raise ValueError("The image could not be decoded.") from error

    if transformations:
        transformed = apply_transformations(np.asarray(image, np.float32) / 255.0, transformations)
        image = Image.fromarray(np.round(transformed * 255.0).astype(np.uint8))

    resized = np.asarray(image.resize((width, height)), dtype=np.uint8)
    return torch.from_numpy(resized.copy()).permute(2, 0, 1).float() / 255.0


def image_aspect_ratio(image_bytes: bytes) -> float:
    """Width over height, read from the image's header without decoding it.

    Used to order a batch of images by how wide they will be, which is cheap
    enough to do for a whole dataset up front. An unreadable header gives 0,
    and the failure is reported when the image is actually decoded.
    """
    try:
        width, height = Image.open(io.BytesIO(image_bytes)).size
    except OSError:
        return 0.0
    return width / height if height else 0.0


def apply_transformations(image: np.ndarray, transformations: list[str]) -> np.ndarray:
    """Applies inference-time transformations to a float image in `[0, 1]`."""
    for transformation, *parameters in (part.split(":") for part in transformations):
        if transformation == "threshold":
            lower_text, upper_text, *rest = parameters
            lower, upper = float(lower_text), float(upper_text)
            if "smooth" not in rest:
                image = ((image >= lower) & (image <= upper)) * image + (image > upper)
            else:
                image = np.clip((image - lower) / (upper - lower), 0.0, 1.0)
            image = image.astype(np.float32)
        elif transformation:
            raise ValueError(f"The transformation '{transformation}' is unknown.")
    return image
