"""Importing checkpoints of the MuSViT comparison harness as Zeus snapshots.

Zeus 2 grew out of the harness `musvit_zeus_comparison`, whose `train.py`
trained two kinds of models this package can run: `zeus` (the `cnn` encoder)
and `musvit_e2e` (the `musvit` encoder). Its checkpoints are `.pt` files
holding the state dict, the vocabulary and the configuration the model was
built from. The network modules and the token map layout of Zeus 2 are the
harness's own, so importing one rewrites only the surroundings: the
configuration becomes `architecture_options.yaml`, the vocabulary becomes
`token_map.txt`, and the state dict loads key for key.

Only checkpoints that store their configuration can be imported — those of the
harness as it was when Zeus 2 was cut from it. Settings of the harness that
Zeus 2 does not carry are refused by name rather than approximated.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .architecture_options import ArchitectureOptions
from .model_options import ModelOptions
from .network.build_network import portable_vit_config
from .token_map import SPECIAL_TOKENS, TokenMap


class UnsupportedCheckpointError(Exception):
    """The checkpoint was trained with a setting Zeus 2 does not support."""


def read_harness_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """The checkpoint's contents. `weights_only=False`, because the harness
    also stored its optimizer and RNG state, which hold numpy arrays."""
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def architecture_from_harness_config(
    config: dict[str, Any], state_dict: dict[str, torch.Tensor]
) -> ArchitectureOptions:
    """The architecture options of a harness model, refusing the harness
    settings that Zeus 2 does not have."""
    model = config["model"]
    inputs = config["input"]
    encoder_type = model["encoder_type"]

    if encoder_type == "zeus":
        # The harness fixed these and did not store them.
        architecture = ArchitectureOptions(
            name="",
            encoder="cnn",
            height=int(model["input_height"]),
            rnn_dim=int(model["dim"]),
            rnn_layers_decoder=1,
            dropout=float(model["dropout"]),
            cnn_dim=32,
            cnn_resblocks=2,
            cnn_stages=3,
            rnn_layers=2,
            timestep_width=int(model["timestep_width"]),
        )
    elif encoder_type == "musvit_e2e":
        if model.get("musvit_input") != "interpolate":
            raise UnsupportedCheckpointError(
                f"The backbone reads the '{model.get('musvit_input')}' input; "
                + "Zeus 2 supports only 'interpolate'."
            )
        if model.get("feature_layout") != "columns":
            raise UnsupportedCheckpointError(
                f"The features are in the '{model.get('feature_layout')}' layout; "
                + "Zeus 2 supports only 'columns'."
            )
        if inputs.get("stave_width") is None:
            raise UnsupportedCheckpointError(
                "The staves keep their aspect ratio ('--stave-width aspect'); "
                + "Zeus 2 supports only a fixed stave width."
            )
        if model.get("finetune_method") == "lora" or any("lora_" in key for key in state_dict):
            raise UnsupportedCheckpointError(
                "The backbone was fine-tuned with LoRA, which Zeus 2 does not support yet."
            )
        if model.get("vit_config") is None:
            raise UnsupportedCheckpointError(
                "The checkpoint does not store the configuration of its backbone ViT."
            )
        architecture = ArchitectureOptions(
            name="",
            encoder="musvit",
            height=int(model["stave_height"]),
            width=int(inputs["stave_width"]),
            musvit_model=str(model["musvit_model"]),
            vit_config=portable_vit_config(dict(model["vit_config"])),
            rnn_dim=int(model["dim"]),
            rnn_layers_decoder=1,
            dropout=float(model["dropout"]),
        )
    elif encoder_type == "musvit":
        raise UnsupportedCheckpointError(
            "It is a model of pre-extracted MuSViT features ('--model musvit'), "
            + "which cannot read images; Zeus 2 does not support it."
        )
    else:
        raise UnsupportedCheckpointError(f"Unknown harness model type '{encoder_type}'.")

    architecture.name = well_known_name(architecture) or f"imported-{architecture.encoder}"
    return architecture


def well_known_name(architecture: ArchitectureOptions) -> str | None:
    """The name of the well-known architecture this one equals, if any."""
    from .architecture_options import WELL_KNOWN_ARCHITECTURES

    ignored = {"name", "vit_config"}
    ours = {key: value for key, value in asdict(architecture).items() if key not in ignored}
    for name in WELL_KNOWN_ARCHITECTURES:
        known = ArchitectureOptions.from_well_known(name)
        theirs = {key: value for key, value in asdict(known).items() if key not in ignored}
        if ours == theirs:
            return name
    return None


def token_map_from_harness_vocabulary(vocabulary: dict[str, Any]) -> TokenMap:
    """The token map of a harness vocabulary, a `token2id` mapping."""
    token_to_id: dict[str, int] = dict(vocabulary.get("token2id", vocabulary))
    tokens = [token for token, _ in sorted(token_to_id.items(), key=lambda item: item[1])]
    if [token_to_id[token] for token in tokens] != list(range(len(tokens))):
        raise UnsupportedCheckpointError("The vocabulary's indices are not contiguous.")
    if tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
        raise UnsupportedCheckpointError(
            f"The vocabulary does not start with {' '.join(SPECIAL_TOKENS)}."
        )
    return TokenMap.with_special_tokens(tokens[len(SPECIAL_TOKENS) :])


def import_harness_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    input_subdivisions: list[str],
    musibot_model_name: str,
    musibot_model_version: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Writes a harness checkpoint as a Zeus snapshot folder.

    The weights are loaded strictly into the network the configuration
    describes, so a checkpoint that does not fit its own configuration fails
    here rather than when the snapshot is used.

    :returns: What the harness recorded about the checkpoint and that Zeus
        keeps elsewhere: its epoch, and the generation length and image width
        it was evaluated with.
    """
    from .zeus import Zeus

    checkpoint = read_harness_checkpoint(checkpoint_path)
    config = checkpoint.get("config")
    if config is None:
        raise UnsupportedCheckpointError(
            "The checkpoint does not store its configuration; it was written by a "
            + "version of the harness from before Zeus 2 was cut from it."
        )
    state_dict: dict[str, torch.Tensor] = checkpoint["model"]

    zeus = Zeus(
        architecture_options=architecture_from_harness_config(config, state_dict),
        token_map=token_map_from_harness_vocabulary(checkpoint["vocab"]),
        model_options=ModelOptions(
            input_subdivisions=input_subdivisions,
            musibot_model_name=musibot_model_name,
            musibot_model_version=musibot_model_version,
        ),
        device="cpu",
    )
    zeus.load_state_dict(state_dict)
    zeus.store(output_path, overwrite=overwrite)

    return {
        "epoch": checkpoint.get("epoch"),
        "max_prediction_length": config["model"].get("max_length"),
        "max_image_width": config["input"].get("max_image_width"),
    }
