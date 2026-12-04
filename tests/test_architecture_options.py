"""Tests for the architecture options: the presets, the per-encoder checks,
and the YAML file every snapshot carries.

No torch here: the options are plain data, and checking them must stay cheap.
"""

from pathlib import Path

import pytest

from zeus.model.architecture_options import (
    MUSVIT_PATCH_SIZE,
    WELL_KNOWN_ARCHITECTURES,
    ArchitectureOptions,
)


@pytest.mark.parametrize("name", WELL_KNOWN_ARCHITECTURES)
def test_every_preset_loads_under_its_own_name(name: str) -> None:
    assert ArchitectureOptions.from_well_known(name).name == name


def test_the_cnn_presets_use_the_cnn_encoder() -> None:
    assert ArchitectureOptions.from_well_known("grand24").encoder == "cnn"
    assert ArchitectureOptions.from_well_known("solo26").encoder == "cnn"


def test_the_musvit_preset_is_the_thesis_architecture() -> None:
    """The MuSViT+Zeus model of the comparison harness: 96x1024 stave bands
    read by the pre-trained MuSViT, a 256-wide adapter, a one-layer decoder."""
    musvit26 = ArchitectureOptions.from_well_known("musvit26")

    assert musvit26.encoder == "musvit"
    assert (musvit26.height, musvit26.width) == (96, 1024)
    assert musvit26.musvit_model == "PRAIG/musvit"
    assert musvit26.rnn_dim == 256
    assert musvit26.rnn_layers_decoder == 1


def test_an_unknown_preset_is_refused_naming_the_known_ones() -> None:
    with pytest.raises(ValueError, match="musvit26"):
        ArchitectureOptions.from_well_known("grand99")


def test_a_cnn_encoder_without_its_fields_is_refused() -> None:
    with pytest.raises(ValueError, match="cnn_dim"):
        ArchitectureOptions(name="x", height=96, encoder="cnn")


def test_a_musvit_encoder_needs_a_width() -> None:
    with pytest.raises(ValueError, match="width"):
        ArchitectureOptions(name="x", height=96, encoder="musvit", musvit_model="m")


def test_a_musvit_encoder_needs_weights_to_start_from() -> None:
    with pytest.raises(ValueError, match="musvit_model"):
        ArchitectureOptions(name="x", height=96, encoder="musvit", width=1024)


@pytest.mark.parametrize(("height", "width"), [(100, 1024), (96, 1000), (0, 1024)])
def test_a_stave_band_must_be_whole_patches(height: int, width: int) -> None:
    with pytest.raises(ValueError, match=f"patch size {MUSVIT_PATCH_SIZE}"):
        ArchitectureOptions(
            name="x", height=height, encoder="musvit", width=width, musvit_model="m"
        )


def test_an_unknown_encoder_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown encoder"):
        ArchitectureOptions(name="x", height=96, encoder="transformer")  # type: ignore[arg-type]


@pytest.mark.parametrize("name", WELL_KNOWN_ARCHITECTURES)
def test_options_survive_a_trip_through_a_snapshot(name: str, tmp_path: Path) -> None:
    written = ArchitectureOptions.from_well_known(name)
    written.write_to_model_folder(tmp_path)

    assert ArchitectureOptions.from_model_folder(tmp_path) == written


def test_a_musvit_snapshot_keeps_the_vit_config(tmp_path: Path) -> None:
    """What lets the snapshot build its backbone without downloading anything."""
    written = ArchitectureOptions.from_well_known("musvit26")
    written.vit_config = {"hidden_size": 768, "num_hidden_layers": 12, "image_size": [96, 1024]}
    written.write_to_model_folder(tmp_path)

    assert ArchitectureOptions.from_model_folder(tmp_path).vit_config == written.vit_config


def test_a_cnn_snapshot_file_has_no_musvit_fields(tmp_path: Path) -> None:
    """So it reads as it did before the `musvit` encoder existed."""
    ArchitectureOptions.from_well_known("solo26").write_to_model_folder(tmp_path)

    text = (tmp_path / "architecture_options.yaml").read_text()

    assert "width" not in text.replace("timestep_width", "")
    assert "musvit" not in text and "vit_config" not in text


def test_a_snapshot_from_before_the_encoder_field_reads_as_cnn(tmp_path: Path) -> None:
    """Snapshots written before Zeus 2 had no `encoder`, and all were `cnn`."""
    (tmp_path / "architecture_options.yaml").write_text(
        "name: solo26\nheight: 96\ncnn_dim: 32\ncnn_resblocks: 2\ncnn_stages: 3\n"
        + "rnn_dim: 192\nrnn_layers: 2\nrnn_layers_decoder: 1\ntimestep_width: 16\n"
        + "dropout: 0.2\n"
    )

    assert ArchitectureOptions.from_model_folder(tmp_path).encoder == "cnn"
