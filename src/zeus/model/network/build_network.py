from dataclasses import replace
from typing import Any

from ..architecture_options import ArchitectureOptions
from ..token_map import TokenMap
from .cnn_encoder import CnnEncoder
from .decoder import ZeusDecoder
from .musvit_encoder import MusvitBackbone, MusvitEncoder, build_vit, load_pretrained_vit
from .zeus_network import ZeusNetwork


def build_network(
    architecture_options: ArchitectureOptions,
    token_map: TokenMap,
    hf_token: str | None = None,
) -> tuple[ZeusNetwork, ArchitectureOptions]:
    """Builds the network an architecture describes, with fresh weights.

    A `musvit` architecture without a `vit_config` is a new model, whose
    backbone is downloaded pre-trained; the configuration of the downloaded
    ViT is then filled into the returned architecture options, so that a
    snapshot of this model can be rebuilt without downloading anything. With a
    `vit_config`, the backbone is built untrained, for weights from a snapshot.

    :returns: The network, and the architecture options it was built from.
    """
    if architecture_options.rnn_layers_decoder != 1:
        raise NotImplementedError(
            "Zeus 2 has a single-layer decoder, but the architecture asks for "
            + f"{architecture_options.rnn_layers_decoder} decoder layers."
        )

    dim = architecture_options.rnn_dim
    encoder: CnnEncoder | MusvitEncoder

    if architecture_options.encoder == "cnn":
        # Present for the cnn encoder, as ArchitectureOptions validates.
        assert architecture_options.cnn_dim is not None
        assert architecture_options.cnn_stages is not None
        assert architecture_options.cnn_resblocks is not None
        assert architecture_options.timestep_width is not None
        assert architecture_options.rnn_layers is not None
        encoder = CnnEncoder(
            dim=dim,
            cnn_dim=architecture_options.cnn_dim,
            cnn_stages=architecture_options.cnn_stages,
            cnn_resblocks=architecture_options.cnn_resblocks,
            height=architecture_options.height,
            timestep_width=architecture_options.timestep_width,
            rnn_layers=architecture_options.rnn_layers,
            dropout=architecture_options.dropout,
        )
    else:
        width = architecture_options.width
        assert width is not None
        if architecture_options.vit_config is not None:
            vit = build_vit(architecture_options.vit_config)
        else:
            assert architecture_options.musvit_model is not None
            vit = load_pretrained_vit(architecture_options.musvit_model, token=hf_token)
            vit_config: Any = vit.config
            architecture_options = replace(
                architecture_options, vit_config=portable_vit_config(vit_config.to_dict())
            )
        backbone = MusvitBackbone(vit, height=architecture_options.height, width=width)
        encoder = MusvitEncoder(backbone, dim=dim, dropout=architecture_options.dropout)

    decoder = ZeusDecoder(
        vocab_size=len(token_map),
        dim=dim,
        bos_idx=token_map.bos_token_index,
        eos_idx=token_map.eos_token_index,
        pad_idx=token_map.padding_token_index,
    )
    return ZeusNetwork(encoder, decoder), architecture_options


def portable_vit_config(vit_config: dict) -> dict:
    """The ViT configuration without the entries that describe where and how
    it was downloaded rather than the network, which have no business in a
    snapshot's architecture."""
    dropped = {"_name_or_path", "transformers_version", "architectures", "torch_dtype", "dtype"}
    return {key: value for key, value in vit_config.items() if key not in dropped}
