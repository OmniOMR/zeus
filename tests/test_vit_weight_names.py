"""Tests for keeping snapshots independent of the installed transformers.

Snapshots store the backbone under the transformers 4 names. The published
MuSViT weights and the comparison harness's checkpoints use those names, and
transformers 5 renamed them, so a slip in the translation would break exactly
the checkpoints that must keep loading.
"""

from zeus.model.network.vit_weight_names import (
    BACKBONE_PREFIX,
    canonical_state_dict,
    state_dict_for,
    to_canonical_name,
    to_transformers5_name,
    uses_transformers5_names,
)

TRANSFORMERS4_LAYER = [
    "attention.attention.query.weight",
    "attention.attention.query.bias",
    "attention.attention.key.weight",
    "attention.attention.key.bias",
    "attention.attention.value.weight",
    "attention.attention.value.bias",
    "attention.output.dense.weight",
    "attention.output.dense.bias",
    "intermediate.dense.weight",
    "intermediate.dense.bias",
    "output.dense.weight",
    "output.dense.bias",
    "layernorm_before.weight",
    "layernorm_before.bias",
    "layernorm_after.weight",
    "layernorm_after.bias",
]

TRANSFORMERS4_KEYS = [
    BACKBONE_PREFIX + key
    for key in [
        "embeddings.cls_token",
        "embeddings.position_embeddings",
        "embeddings.patch_embeddings.projection.weight",
        "embeddings.patch_embeddings.projection.bias",
        *[f"encoder.layer.{layer}.{name}" for layer in (0, 11) for name in TRANSFORMERS4_LAYER],
        "layernorm.weight",
        "layernorm.bias",
    ]
] + ["encoder.proj.0.weight", "decoder.fc_out.weight"]


def test_the_attention_projections_get_their_transformers_5_names() -> None:
    assert (
        to_transformers5_name(BACKBONE_PREFIX + "encoder.layer.3.attention.attention.query.weight")
        == BACKBONE_PREFIX + "layers.3.attention.q_proj.weight"
    )
    assert (
        to_transformers5_name(BACKBONE_PREFIX + "encoder.layer.11.output.dense.bias")
        == BACKBONE_PREFIX + "layers.11.mlp.fc2.bias"
    )


def test_the_names_round_trip() -> None:
    renamed = [to_transformers5_name(key) for key in TRANSFORMERS4_KEYS]

    assert uses_transformers5_names(renamed)
    assert not uses_transformers5_names(TRANSFORMERS4_KEYS)
    assert [to_canonical_name(key) for key in renamed] == TRANSFORMERS4_KEYS
    assert len(set(renamed)) == len(renamed)


def test_the_translation_is_idempotent() -> None:
    for key in TRANSFORMERS4_KEYS:
        assert to_canonical_name(key) == key
        renamed = to_transformers5_name(key)
        assert to_transformers5_name(renamed) == renamed


def test_weights_outside_the_backbone_are_left_alone() -> None:
    assert to_transformers5_name("encoder.lstm.weight_ih_l0") == "encoder.lstm.weight_ih_l0"
    assert to_canonical_name("decoder.embedding.weight") == "decoder.embedding.weight"


def test_a_state_dict_takes_the_naming_of_the_installed_network() -> None:
    stored = canonical_state_dict({to_transformers5_name(key): 0 for key in TRANSFORMERS4_KEYS})
    installed5 = [to_transformers5_name(key) for key in TRANSFORMERS4_KEYS]

    assert list(stored) == TRANSFORMERS4_KEYS
    assert list(state_dict_for(stored, installed5)) == installed5
    assert list(state_dict_for(stored, TRANSFORMERS4_KEYS)) == TRANSFORMERS4_KEYS


def test_the_installed_transformers_names_its_vit_one_of_the_two_ways() -> None:
    """Pins the translation to the real library, whichever version it is."""
    from transformers import ViTConfig, ViTModel

    config = ViTConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        image_size=32,
        patch_size=16,
    )
    vit = ViTModel(config, add_pooling_layer=False)
    installed = [BACKBONE_PREFIX + key for key in vit.state_dict()]

    expected = {
        BACKBONE_PREFIX + key
        for key in [
            "embeddings.cls_token",
            "embeddings.position_embeddings",
            "embeddings.patch_embeddings.projection.weight",
            "embeddings.patch_embeddings.projection.bias",
            *[f"encoder.layer.{layer}.{name}" for layer in (0, 1) for name in TRANSFORMERS4_LAYER],
            "layernorm.weight",
            "layernorm.bias",
        ]
    }
    assert set(canonical_state_dict(dict.fromkeys(installed))) == expected
    assert set(state_dict_for(dict.fromkeys(expected), installed)) == set(installed)
