"""Tests for importing the checkpoints of the MuSViT comparison harness.

Zeus 2 supports a subset of what the harness could train, and a checkpoint
outside it must be refused with the reason rather than imported wrong.
"""

from pathlib import Path

import pytest
import torch

from zeus.model.architecture_options import ArchitectureOptions
from zeus.model.harness_checkpoint import (
    UnsupportedCheckpointError,
    architecture_from_harness_config,
    import_harness_checkpoint,
    token_map_from_harness_vocabulary,
)
from zeus.model.inference_options import InferenceOptions
from zeus.model.token_map import SPECIAL_TOKENS, TokenMap
from zeus.model.zeus import Zeus

VIT_CONFIG = {"hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2}


def zeus_config() -> dict:
    return {
        "model": {
            "encoder_type": "zeus",
            "input_height": 96,
            "dim": 192,
            "dropout": 0.2,
            "timestep_width": 16,
            "max_length": 700,
        },
        "input": {"max_image_width": 1536},
    }


def musvit_config(**model_overrides) -> dict:
    return {
        "model": {
            "encoder_type": "musvit_e2e",
            "musvit_input": "interpolate",
            "feature_layout": "columns",
            "finetune_method": "full",
            "stave_height": 96,
            "musvit_model": "PRAIG/musvit",
            "vit_config": {**VIT_CONFIG, "_name_or_path": "PRAIG/musvit"},
            "dim": 256,
            "dropout": 0.2,
            **model_overrides,
        },
        "input": {"stave_width": 1024},
    }


def test_the_classic_harness_model_is_solo26() -> None:
    assert architecture_from_harness_config(zeus_config(), {}).name == "solo26"


def test_the_thesis_musvit_model_is_musvit26() -> None:
    architecture = architecture_from_harness_config(musvit_config(), {})

    assert architecture.name == "musvit26"
    assert architecture == ArchitectureOptions(
        name="musvit26",
        encoder="musvit",
        height=96,
        width=1024,
        musvit_model="PRAIG/musvit",
        vit_config=VIT_CONFIG,
        rnn_dim=256,
    )


def test_an_architecture_no_preset_matches_is_named_after_its_encoder() -> None:
    config = zeus_config()
    config["model"]["dim"] = 64

    assert architecture_from_harness_config(config, {}).name == "imported-cnn"


@pytest.mark.parametrize(
    ("config", "state_dict", "reason"),
    [
        (musvit_config(musvit_input="canvas"), {}, "'canvas' input"),
        (musvit_config(feature_layout="raster"), {}, "'raster' layout"),
        (musvit_config(finetune_method="lora"), {}, "LoRA"),
        (musvit_config(), {"encoder.backbone.vit.lora_A": torch.zeros(1)}, "LoRA"),
        (musvit_config(vit_config=None), {}, "configuration of its backbone"),
        ({**musvit_config(), "input": {"stave_width": None}}, {}, "aspect ratio"),
        ({"model": {"encoder_type": "musvit"}, "input": {}}, {}, "pre-extracted"),
        ({"model": {"encoder_type": "resnet"}, "input": {}}, {}, "Unknown"),
    ],
)
def test_unsupported_harness_settings_are_refused(config, state_dict, reason: str) -> None:
    with pytest.raises(UnsupportedCheckpointError, match=reason):
        architecture_from_harness_config(config, state_dict)


def test_the_harness_vocabulary_becomes_the_same_token_map() -> None:
    tokens = [*SPECIAL_TOKENS, "measure", "C4"]

    token_map = token_map_from_harness_vocabulary(
        {"token2id": {token: index for index, token in enumerate(tokens)}}
    )

    assert token_map.tokens == tokens


def test_a_vocabulary_in_another_layout_is_refused() -> None:
    with pytest.raises(UnsupportedCheckpointError, match="does not start with"):
        token_map_from_harness_vocabulary({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3})


def test_a_checkpoint_imports_into_a_snapshot_that_predicts_the_same(tmp_path: Path) -> None:
    """The whole path: a harness checkpoint in, a Zeus snapshot out, and the
    snapshot predicting what the network it came from predicts."""
    token_map = TokenMap.with_special_tokens(["measure", "C4", "quarter"])
    torch.manual_seed(0)
    original = Zeus(ArchitectureOptions.from_well_known("solo26"), token_map, device="cpu")
    checkpoint_path = tmp_path / "zeus_best.pt"
    torch.save(
        {
            "model": original.network.state_dict(),
            "vocab": {"token2id": {token: i for i, token in enumerate(token_map.tokens)}},
            "config": zeus_config(),
            "epoch": 12,
        },
        checkpoint_path,
    )

    recorded = import_harness_checkpoint(
        checkpoint_path,
        tmp_path / "imported.model",
        input_subdivisions=["Staves"],
        musibot_model_name="imported",
        musibot_model_version="1",
    )
    imported = Zeus.load(tmp_path / "imported.model", device="cpu")

    assert recorded == {"epoch": 12, "max_prediction_length": 700, "max_image_width": 1536}
    assert imported.architecture_options.name == "solo26"
    images = [_an_image(300), _an_image(150)]
    options = InferenceOptions(batch_size=2, max_prediction_length=5)
    assert imported.predict(images, options) == original.predict(images, options)


def test_a_checkpoint_without_its_configuration_is_refused(tmp_path: Path) -> None:
    torch.save({"model": {}, "vocab": {}}, tmp_path / "old.pt")

    with pytest.raises(UnsupportedCheckpointError, match="does not store its configuration"):
        import_harness_checkpoint(
            tmp_path / "old.pt",
            tmp_path / "imported.model",
            input_subdivisions=["Staves"],
            musibot_model_name="imported",
            musibot_model_version="1",
        )


def _an_image(width: int) -> bytes:
    import cv2
    import numpy as np

    pixels = np.random.default_rng(width).integers(0, 255, size=(80, width), dtype=np.uint8)
    return cv2.imencode(".png", pixels)[1].tobytes()
