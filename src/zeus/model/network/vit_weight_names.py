"""Keeping snapshots independent of the installed transformers version.

transformers 5 renamed the weights of its ViT: `encoder.layer.N` became
`layers.N`, `attention.attention.query` became `attention.q_proj`, and so on.
A state dict saved as-is would therefore carry the naming of whichever
version happened to be installed, and would not load under the other one —
which would make a snapshot's loadability depend on a library version nobody
thinks to record, and would break the checkpoints of the MuSViT comparison
harness, trained under either.

So snapshots store the backbone under one canonical naming, the transformers
4 one — what the published MuSViT weights use, and what transformers 5 itself
converts from — and the state dict is translated to the installed naming when
it is loaded. Every function here is idempotent: a key already in the target
naming passes through unchanged, so a state dict in either naming can be
handed to either function.
"""

import re

BACKBONE_PREFIX = "encoder.backbone.vit."
"""Where the ViT's weights sit in the state dict of a `ZeusNetwork`."""

_PROJECTIONS = {"query": "q", "key": "k", "value": "v"}


def to_canonical_name(key: str) -> str:
    """A ViT weight name in the transformers 4 naming."""
    if not key.startswith(BACKBONE_PREFIX):
        return key
    name = key[len(BACKBONE_PREFIX) :]
    name = re.sub(
        r"^layers\.(\d+)\.attention\.([qkv])_proj\.",
        lambda match: (
            f"encoder.layer.{match.group(1)}.attention.attention."
            + {short: long for long, short in _PROJECTIONS.items()}[match.group(2)]
            + "."
        ),
        name,
    )
    name = re.sub(
        r"^layers\.(\d+)\.attention\.o_proj\.", r"encoder.layer.\1.attention.output.dense.", name
    )
    name = re.sub(r"^layers\.(\d+)\.mlp\.fc1\.", r"encoder.layer.\1.intermediate.dense.", name)
    name = re.sub(r"^layers\.(\d+)\.mlp\.fc2\.", r"encoder.layer.\1.output.dense.", name)
    name = re.sub(r"^layers\.(\d+)\.", r"encoder.layer.\1.", name)
    return BACKBONE_PREFIX + name


def to_transformers5_name(key: str) -> str:
    """A ViT weight name in the transformers 5 naming."""
    if not key.startswith(BACKBONE_PREFIX):
        return key
    name = key[len(BACKBONE_PREFIX) :]
    name = re.sub(
        r"^encoder\.layer\.(\d+)\.attention\.attention\.(query|key|value)\.",
        lambda match: f"layers.{match.group(1)}.attention.{_PROJECTIONS[match.group(2)]}_proj.",
        name,
    )
    name = re.sub(
        r"^encoder\.layer\.(\d+)\.attention\.output\.dense\.", r"layers.\1.attention.o_proj.", name
    )
    name = re.sub(r"^encoder\.layer\.(\d+)\.intermediate\.dense\.", r"layers.\1.mlp.fc1.", name)
    name = re.sub(r"^encoder\.layer\.(\d+)\.output\.dense\.", r"layers.\1.mlp.fc2.", name)
    name = re.sub(r"^encoder\.layer\.(\d+)\.", r"layers.\1.", name)
    return BACKBONE_PREFIX + name


def uses_transformers5_names(keys: list[str]) -> bool:
    """Whether a state dict's ViT weights are in the transformers 5 naming."""
    return any(key.startswith(BACKBONE_PREFIX + "layers.") for key in keys)


def canonical_state_dict(state_dict: dict) -> dict:
    """The state dict with its ViT weights in the canonical naming, for storing."""
    return {to_canonical_name(key): value for key, value in state_dict.items()}


def state_dict_for(state_dict: dict, installed_keys: list[str]) -> dict:
    """The state dict with its ViT weights in the naming of a network whose
    own state dict has `installed_keys`, whichever naming it came in."""
    rename = (
        to_transformers5_name if uses_transformers5_names(installed_keys) else to_canonical_name
    )
    return {rename(key): value for key, value in state_dict.items()}
