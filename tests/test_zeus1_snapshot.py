"""Tests for recognizing Zeus 1 snapshots, which Zeus 2 refuses with a message
that says how to keep using them rather than with a missing-file error."""

from pathlib import Path

import pytest

from zeus.model.zeus1_snapshot import (
    ZEUS1_INSTALL,
    Zeus1SnapshotError,
    is_zeus1_snapshot,
    refuse_zeus1_snapshot,
)


@pytest.mark.parametrize("file_name", ["weights.h5", "tags.txt", "options.json"])
def test_a_folder_with_a_zeus_1_file_is_a_zeus_1_snapshot(file_name: str, tmp_path: Path) -> None:
    (tmp_path / file_name).write_text("")

    assert is_zeus1_snapshot(tmp_path)


def test_a_zeus_1_token_map_marks_a_zeus_1_snapshot(tmp_path: Path) -> None:
    """Even with the weights missing, the token map gives Zeus 1 away."""
    (tmp_path / "token_map.txt").write_text("<bos/eos>\n<unk>\nmeasure\n")

    assert is_zeus1_snapshot(tmp_path)


def test_a_zeus_2_snapshot_is_not_one(tmp_path: Path) -> None:
    (tmp_path / "weights.pt").write_bytes(b"")
    (tmp_path / "token_map.txt").write_text("<bos>\n<eos>\n<pad>\n<unk>\nmeasure\n")

    assert not is_zeus1_snapshot(tmp_path)
    refuse_zeus1_snapshot(tmp_path)


def test_the_refusal_says_what_the_snapshot_is_and_how_to_use_it(tmp_path: Path) -> None:
    (tmp_path / "weights.h5").write_bytes(b"")

    with pytest.raises(Zeus1SnapshotError) as raised:
        refuse_zeus1_snapshot(tmp_path)

    message = str(raised.value)
    assert "trained with Zeus 1" in message
    assert "downgrade" in message
    assert ZEUS1_INSTALL in message
