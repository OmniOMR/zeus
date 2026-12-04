"""Tests for the model itself: snapshots that load back into the same model,
the refusal of Zeus 1 snapshots, and one epoch of training end to end.

The architectures are tiny and randomly initialized, so this exercises the
plumbing — the snapshot format, the per-encoder input, the logdir — and says
nothing about how well Zeus reads music. It is the slowest file of the suite,
at a few seconds, because it is the only one that runs the network.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from zeus.data.shuffled_view import ShuffledView
from zeus.data.zeus_dataset import ZeusDataset, ZeusDatasetSample
from zeus.model.architecture_options import ArchitectureOptions
from zeus.model.inference_options import InferenceOptions
from zeus.model.network.vit_weight_names import BACKBONE_PREFIX
from zeus.model.token_map import TokenMap
from zeus.model.training_options import TrainingOptions
from zeus.model.zeus import WEIGHTS_FILE, Zeus
from zeus.model.zeus1_snapshot import Zeus1SnapshotError

TOKEN_MAP = TokenMap.with_special_tokens(["measure", "C4", "D4", "quarter"])

TINY_CNN = ArchitectureOptions(
    name="tiny-cnn",
    encoder="cnn",
    height=32,
    cnn_dim=4,
    cnn_resblocks=1,
    cnn_stages=2,
    rnn_dim=16,
    rnn_layers=1,
    timestep_width=4,
)

TINY_MUSVIT = ArchitectureOptions(
    name="tiny-musvit",
    encoder="musvit",
    height=32,
    width=64,
    rnn_dim=16,
    musvit_model="none",
    vit_config={
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": 32,
        "image_size": 32,
        "patch_size": 16,
    },
)

OPTIONS = InferenceOptions(batch_size=2, max_prediction_length=6)


def an_image(width: int, height: int = 40) -> bytes:
    pixels = np.random.default_rng(width).integers(0, 255, size=(height, width), dtype=np.uint8)
    return cv2.imencode(".png", pixels)[1].tobytes()


IMAGES = [an_image(120), an_image(60), an_image(200)]


@pytest.mark.parametrize("architecture", [TINY_CNN, TINY_MUSVIT], ids=["cnn", "musvit"])
def test_a_snapshot_loads_back_into_the_same_model(
    architecture: ArchitectureOptions, tmp_path: Path
) -> None:
    torch.manual_seed(0)
    zeus = Zeus(architecture, TOKEN_MAP, device="cpu")
    zeus.store(tmp_path / "snapshot")

    loaded = Zeus.load(tmp_path / "snapshot", device="cpu")

    assert loaded.architecture_options == zeus.architecture_options
    assert loaded.token_map.tokens == TOKEN_MAP.tokens
    for key, value in zeus.network.state_dict().items():
        assert torch.equal(loaded.network.state_dict()[key], value), key
    assert loaded.predict(IMAGES, OPTIONS) == zeus.predict(IMAGES, OPTIONS)


def test_a_musvit_snapshot_stores_its_backbone_under_the_transformers_4_names(
    tmp_path: Path,
) -> None:
    """So that it loads whichever transformers is installed."""
    Zeus(TINY_MUSVIT, TOKEN_MAP, device="cpu").store(tmp_path / "snapshot")

    keys = torch.load(tmp_path / "snapshot" / WEIGHTS_FILE, weights_only=True).keys()

    assert BACKBONE_PREFIX + "encoder.layer.0.attention.attention.query.weight" in keys
    assert not any(key.startswith(BACKBONE_PREFIX + "layers.") for key in keys)


def test_predictions_do_not_depend_on_the_batch_size() -> None:
    """Padding a narrow image to the widest of its batch must not change what
    is read off it, and the predictions come back in the order given."""
    torch.manual_seed(0)
    zeus = Zeus(TINY_CNN, TOKEN_MAP, device="cpu")

    one_by_one = zeus.predict(IMAGES, InferenceOptions(batch_size=1, max_prediction_length=6))

    assert zeus.predict(IMAGES, OPTIONS) == one_by_one


def test_loading_a_zeus_1_snapshot_says_to_downgrade(tmp_path: Path) -> None:
    (tmp_path / "weights.h5").write_bytes(b"")
    (tmp_path / "token_map.txt").write_text("<bos/eos>\n<unk>\n")

    with pytest.raises(Zeus1SnapshotError, match="downgrade"):
        Zeus.load(tmp_path, device="cpu")


def test_loading_a_missing_snapshot_says_so(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no model snapshot"):
        Zeus.load(tmp_path / "nonesuch", device="cpu")


def test_one_epoch_of_training_leaves_the_usual_logdir(tmp_path: Path) -> None:
    samples = [
        ZeusDatasetSample(f"s{i}", an_image(60 + 20 * i), "measure C4 quarter D4 quarter")
        for i in range(4)
    ]
    dataset = ZeusDataset("tiny", samples)
    zeus = Zeus(TINY_CNN, TOKEN_MAP, device="cpu")

    zeus.train(
        ShuffledView.create_unshuffled_for(dataset),
        dev_datasets=[dataset],
        test_datasets=[],
        training_options=TrainingOptions(
            epochs=1,
            evaluation_from=1,
            evaluation_each=1,
            is_finetuning=False,
            batch_size=2,
            data_workers=0,
        ),
        inference_options_for_evaluation=OPTIONS,
        logdir_path=tmp_path,
    )

    assert (tmp_path / "snapshots" / "final.model" / WEIGHTS_FILE).is_file()
    assert any((tmp_path / "train").iterdir())
    assert Zeus.load(tmp_path / "snapshots" / "final.model", device="cpu").predict(IMAGES, OPTIONS)
