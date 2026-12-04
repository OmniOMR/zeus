"""Recognizing the snapshots Zeus 2 cannot load, and saying so.

Zeus 1 was a TensorFlow model. Its snapshots hold Keras weights in `weights.h5`
— or, from 2024, `tags.txt` and `options.json` — which mean nothing to the
torch network of Zeus 2, and nothing converts them. Rather than failing on a
missing `weights.pt`, which would suggest the snapshot is broken, loading one
says what it is and how to keep using it.
"""

from pathlib import Path

ZEUS1_FILES = ("weights.h5", "tags.txt", "options.json")
"""Files only a Zeus 1 snapshot has."""

ZEUS1_TOKEN_MAP_START = "<bos/eos>"
"""The first token of a Zeus 1 `token_map.txt`; Zeus 2 starts with `<bos>`."""

ZEUS1_INSTALL = "pip install 'zeus @ git+https://github.com/OmniOMR/zeus.git@v1.1.0'"


class Zeus1SnapshotError(Exception):
    """The snapshot was made by Zeus 1, which Zeus 2 cannot load."""


def is_zeus1_snapshot(model_folder_path: Path) -> bool:
    """Whether a snapshot folder was written by Zeus 1."""
    if any((model_folder_path / name).exists() for name in ZEUS1_FILES):
        return True
    token_map_path = model_folder_path / "token_map.txt"
    if token_map_path.is_file():
        with open(token_map_path) as file:
            return file.readline().strip() == ZEUS1_TOKEN_MAP_START
    return False


def refuse_zeus1_snapshot(model_folder_path: Path) -> None:
    """Raises `Zeus1SnapshotError` for a Zeus 1 snapshot, with what to do."""
    if is_zeus1_snapshot(model_folder_path):
        raise Zeus1SnapshotError(
            f"The model snapshot {model_folder_path} was trained with Zeus 1 "
            + "(TensorFlow), and Zeus 2 cannot load it. To use it, downgrade to "
            + "Zeus 1, in a python 3.10 virtual environment of its own:\n"
            + f"    {ZEUS1_INSTALL}"
        )
