from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

ARCHITECTURES_FOLDER = Path(__file__).parent / "architectures"
"""Where the named architectures live, one YAML file each."""

WELL_KNOWN_ARCHITECTURES = ("grand24", "solo26", "musvit26")
"""The architectures `from_well_known` accepts, named after their YAML files."""

MUSVIT_PATCH_SIZE = 16
"""The patch size of the MuSViT backbones. Stave bands must be a whole number
of patches high and wide."""


@dataclass
class ArchitectureOptions:
    """
    Parameters for Zeus architecture. Defines a specific
    architecture of the model - specific sizes, dimensions
    and layer counts.

    Zeus has two encoders in front of one decoder. `cnn` is the convolutional
    and recurrent encoder Zeus has always had (`grand24`, `solo26`); `musvit`
    is a pre-trained MuSViT vision transformer followed by a small recurrent
    adapter (`musvit26`). The fields specific to one encoder are None for the
    other.
    """

    name: str
    """Human-readable name of the architecture, e.g. 'grand24'"""

    height: int
    """Image height. For the `musvit` encoder, the height of the stave band,
    a multiple of the patch size."""

    encoder: Literal["cnn", "musvit"] = "cnn"
    """Which encoder reads the image. Absent from every snapshot written
    before the `musvit` encoder existed, all of which are `cnn`."""

    rnn_dim: int = 192
    """RNN dimension. With the `musvit` encoder, the dimension of its adapter."""

    rnn_layers_decoder: int = 1
    """RNN decoder layers."""

    dropout: float = 0.2
    """What dropout rate should be used during model training"""

    # === the `cnn` encoder ===

    cnn_dim: int | None = None
    """CNN dim at original resolution."""

    cnn_resblocks: int | None = None
    """CNN ResNet blocks per layer."""

    cnn_stages: int | None = None
    """CNN layers."""

    rnn_layers: int | None = None
    """RNN layers."""

    timestep_width: int | None = None
    """Timestep width."""

    # === the `musvit` encoder ===

    width: int | None = None
    """The width every stave band is resized to, a multiple of the patch size.
    The pre-trained position embeddings are interpolated to this size."""

    musvit_model: str | None = None
    """The Hugging Face model the backbone was initialized from, e.g.
    'PRAIG/musvit'. Only a new model downloads it; a snapshot holds all of the
    backbone's weights and builds it from `vit_config`."""

    vit_config: dict[str, Any] | None = None
    """The configuration of the backbone ViT, as `ViTConfig.to_dict()`.
    Filled in when the pre-trained backbone is first downloaded, and what lets
    a snapshot be loaded without downloading anything."""

    def __post_init__(self) -> None:
        if self.encoder == "cnn":
            missing = [
                field
                for field in (
                    "cnn_dim",
                    "cnn_resblocks",
                    "cnn_stages",
                    "rnn_layers",
                    "timestep_width",
                )
                if getattr(self, field) is None
            ]
            if missing:
                raise ValueError(f"The cnn encoder needs {', '.join(missing)}.")
        elif self.encoder == "musvit":
            if self.width is None:
                raise ValueError("The musvit encoder needs the stave band width.")
            if self.musvit_model is None and self.vit_config is None:
                raise ValueError(
                    "The musvit encoder needs a pre-trained musvit_model to start "
                    + "from, or the vit_config of a trained one."
                )
            for value, what in ((self.height, "height"), (self.width, "width")):
                if value % MUSVIT_PATCH_SIZE != 0 or value <= 0:
                    raise ValueError(
                        f"The musvit stave band {what} must be a positive multiple "
                        + f"of the patch size {MUSVIT_PATCH_SIZE}, got {value}."
                    )
        else:
            raise ValueError(f"Unknown encoder '{self.encoder}'; use 'cnn' or 'musvit'.")

    @staticmethod
    def from_well_known(architecture_name: str) -> "ArchitectureOptions":
        if architecture_name not in WELL_KNOWN_ARCHITECTURES:
            raise ValueError(
                f"Unknown model architecture: {architecture_name}. "
                + f"Known: {', '.join(WELL_KNOWN_ARCHITECTURES)}."
            )
        return ArchitectureOptions.from_yaml(ARCHITECTURES_FOLDER / f"{architecture_name}.yaml")

    @staticmethod
    def from_model_folder(model_folder_path: Path) -> "ArchitectureOptions":
        """Loads options from the folder of a trained model."""
        return ArchitectureOptions.from_yaml(model_folder_path / "architecture_options.yaml")

    def write_to_model_folder(self, model_folder_path: Path):
        """Writes our architecture options into a model folder"""
        self.write_to_yaml_file(model_folder_path / "architecture_options.yaml")

    @staticmethod
    def from_yaml(file_path: Path) -> "ArchitectureOptions":
        """
        Loads options from `architecture_options.yaml`
        file that is part of a trained model folder.
        """
        with open(file_path) as file:
            yaml_data: dict = yaml.safe_load(file)
            return ArchitectureOptions(**yaml_data)

    def write_to_yaml_file(self, file_path: Path):
        """Writes our architecture options into a yaml file.

        Only the fields of this architecture's encoder are written, so that a
        `cnn` snapshot's file reads exactly as it did before the `musvit`
        encoder existed.
        """
        yaml_data: dict = {key: value for key, value in asdict(self).items() if value is not None}
        with open(file_path, "w") as file:
            yaml.dump(yaml_data, file, sort_keys=False)
