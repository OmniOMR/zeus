"""Tests for the map between LMX tokens and model output indices.

The token map is the one part of a snapshot that is text rather than weights,
and getting it wrong corrupts every prediction silently — a shifted index
decodes to a real but wrong token. These tests are cheap because nothing here
imports torch.
"""

from pathlib import Path

import pytest

from zeus.data.zeus_dataset import ZeusDatasetSample
from zeus.model.token_map import SPECIAL_TOKENS, TokenMap


def a_token_map() -> TokenMap:
    """A small map shaped like a real one: the special tokens first."""
    return TokenMap.with_special_tokens(["measure", "C4", "quarter"])


def test_the_special_tokens_come_first_in_a_fixed_order() -> None:
    """The order the MuSViT comparison harness used, which its checkpoints'
    embedding and output rows follow."""
    token_map = a_token_map()

    assert token_map.tokens[:4] == ["<bos>", "<eos>", "<pad>", "<unk>"]
    assert token_map.bos_token_index == 0
    assert token_map.eos_token_index == 1
    assert token_map.padding_token_index == 2
    assert token_map.unknown_token_index == 3


def test_tokens_and_indices_round_trip() -> None:
    token_map = a_token_map()

    for index, token in enumerate(token_map.tokens):
        assert token_map.token_to_index(token) == index
        assert token_map.index_to_token(index) == token


def test_unknown_token_is_refused_unless_allowed() -> None:
    token_map = a_token_map()

    with pytest.raises(Exception, match="not known to the model"):
        token_map.token_to_index("B-flat-major")

    assert token_map.token_to_index("B-flat-major", allow_unknown_tokens=True) == 3


def test_index_out_of_range_is_refused() -> None:
    token_map = a_token_map()

    with pytest.raises(Exception, match="out of range"):
        token_map.index_to_token(len(token_map))


def test_lmx_encodes_without_boundary_tokens() -> None:
    assert a_token_map().lmx_to_indices("measure C4 quarter") == [4, 5, 6]


def test_decoding_drops_bos_and_padding_and_ends_at_eos() -> None:
    """BOS, EOS and padding are the model's own bookkeeping and are not music,
    and whatever the decoder emits after its first EOS is not a prediction."""
    token_map = a_token_map()

    lmx = token_map.indices_to_lmx([0, 4, 5, 2, 6, 1, 5, 5])

    assert lmx == "measure C4 quarter"


def test_length_is_the_size_of_the_output_layer() -> None:
    assert len(a_token_map()) == 7


def test_duplicate_tokens_are_refused() -> None:
    """Two indices decoding to one token would make the map non-invertible."""
    with pytest.raises(AssertionError, match="duplicates"):
        TokenMap.with_special_tokens(["C4", "C4"])


def test_a_map_from_a_dataset_indexes_tokens_in_first_seen_order() -> None:
    """Deterministic, so that the same training data always gives the same map."""
    samples = [
        ZeusDatasetSample(sample_name="a", image=b"x", lmx="measure C4 quarter"),
        ZeusDatasetSample(sample_name="b", image=b"x", lmx="measure D4 quarter"),
    ]

    token_map = TokenMap.create_from_dataset(samples)

    assert token_map.tokens == SPECIAL_TOKENS + ["measure", "C4", "quarter", "D4"]


def test_a_map_survives_a_trip_through_a_snapshot(tmp_path: Path) -> None:
    written = a_token_map()
    written.write_to_model_folder(tmp_path)

    loaded = TokenMap.load_from_model_folder(tmp_path)

    assert loaded.tokens == written.tokens
    assert loaded.bos_token_index == written.bos_token_index
    assert loaded.eos_token_index == written.eos_token_index
    assert loaded.padding_token_index == written.padding_token_index
    assert loaded.unknown_token_index == written.unknown_token_index


def test_a_zeus_1_map_is_refused(tmp_path: Path) -> None:
    """Zeus 1 shared one token for BOS and EOS and had no padding, so every
    index of its map means something else to a Zeus 2 network."""
    (tmp_path / "token_map.txt").write_text("<bos/eos>\n<unk>\nmeasure\nC4\n")

    with pytest.raises(ValueError, match="not written by Zeus 2"):
        TokenMap.load_from_model_folder(tmp_path)
