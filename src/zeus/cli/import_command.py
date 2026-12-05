import argparse
import sys
from datetime import datetime
from pathlib import Path

from ..model.model_options import KNOWN_SUBDIVISIONS

NAME = "import"

DESCRIPTION = "Imports a checkpoint of the MuSViT comparison harness as a Zeus snapshot"


def define_parser(parser: argparse.ArgumentParser):
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="The harness checkpoint, e.g. 'experiment_results/musvit_e2e_best.pt'",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="The snapshot folder to write, e.g. 'models/musvit-omniomr.model'",
    )
    parser.add_argument(
        "--input-subdivisions",
        required=True,
        type=str,
        nargs="+",
        choices=list(KNOWN_SUBDIVISIONS),
        help="Which Musicorpus page subdivisions the model was trained to read, "
        + "e.g. 'Staves'. The checkpoint does not record it, and it is what a "
        + "Musibot worker announces, so it decides which images the model is sent.",
    )
    parser.add_argument(
        "--name",
        default=None,
        type=str,
        help="The name the snapshot announces to Musibot. Defaults to the "
        + "output folder's name without the '.model' suffix.",
    )
    parser.add_argument(
        "--version",
        default=None,
        type=str,
        help="The version the snapshot announces to Musibot. Defaults to the "
        + "checkpoint's modification time and epoch, e.g. '2026-10-15-153411-e180'.",
    )
    parser.add_argument(
        "--force",
        default=False,
        action="store_true",
        help="Overwrite the output folder if it already exists",
    )


def execute(parser: argparse.ArgumentParser, args: argparse.Namespace):
    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)

    if not checkpoint_path.is_file():
        print("There is no checkpoint at", checkpoint_path, file=sys.stderr)
        sys.exit(2)
    if output_path.exists() and not args.force:
        print("The output folder already exists, use --force to overwrite it.", file=sys.stderr)
        sys.exit(3)

    # deferred, as it imports torch, which is slow
    from ..model.harness_checkpoint import (
        UnsupportedCheckpointError,
        import_harness_checkpoint,
        read_harness_checkpoint,
    )

    name = args.name or output_path.name.removesuffix(".model")
    version = args.version
    if version is None:
        modified = datetime.fromtimestamp(checkpoint_path.stat().st_mtime)
        epoch = read_harness_checkpoint(checkpoint_path).get("epoch")
        version = f"{modified:%Y-%m-%d-%H%M%S}" + (f"-e{epoch}" if epoch is not None else "")

    try:
        recorded = import_harness_checkpoint(
            checkpoint_path=checkpoint_path,
            output_path=output_path,
            input_subdivisions=list(args.input_subdivisions),
            musibot_model_name=name,
            musibot_model_version=version,
            overwrite=bool(args.force),
        )
    except UnsupportedCheckpointError as error:
        print(f"Cannot import {checkpoint_path}: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"Imported {checkpoint_path} as {output_path}, announcing {name} {version}.")
    print(
        "The harness evaluated it with at most "
        + f"{recorded['max_prediction_length']} predicted tokens and images at most "
        + f"{recorded['max_image_width']} px wide; Zeus takes both from its "
        + "inference options instead."
    )
