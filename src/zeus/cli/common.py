"""Arguments and steps several commands share.

Nothing here imports torch at module level; see `run.py` for why that matters.
"""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..model.zeus import Zeus


def add_quiet_tf_flag(parser: argparse.ArgumentParser) -> None:
    """`--quiet-tf`, accepted and ignored.

    Zeus 1 ran on TensorFlow and offered this to silence its logging. Zeus 2
    has no TensorFlow to silence, but scripts and Musibot worker heads start
    Zeus with this flag, and refusing it would break every one of them for no
    gain. Hidden from `--help`, since it does nothing.
    """
    parser.add_argument("--quiet-tf", default=False, action="store_true", help=argparse.SUPPRESS)


def add_device_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        default=None,
        type=str,
        help="The torch device to run on, e.g. 'cuda', 'cuda:1' or 'cpu'. "
        + "Defaults to the first GPU if there is one, the CPU otherwise.",
    )


def load_snapshot_or_exit(snapshot_path: Path, device: str | None) -> "Zeus":
    """Loads a snapshot, or explains on stderr why it cannot be loaded and exits."""
    from ..model.zeus import Zeus
    from ..model.zeus1_snapshot import Zeus1SnapshotError

    try:
        return Zeus.load(snapshot_path, device=device)
    except (Zeus1SnapshotError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        sys.exit(2)
