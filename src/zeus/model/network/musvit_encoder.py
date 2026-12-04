"""The `musvit` encoder: a pre-trained MuSViT vision transformer, then an adapter.

MuSViT (https://huggingface.co/PRAIG/musvit) is a ViT pre-trained on whole
pages of music. Here it reads one stave band — the stave resized to a fixed
height and width, both multiples of the patch size — with its position
embeddings interpolated to that size, as its model card recommends for
fine-tuning. The patch grid it produces becomes a sequence of one timestep per
patch column, the column's rows concatenated, which keeps the vertical position
of every patch, i.e. the pitch. A projection and a bidirectional LSTM adapt
that sequence to the decoder.

The backbone is frozen unless training unfreezes it (see `set_trainable`).
Fine-tuning goes through two methods only, `set_trainable` and
`trainable_parameters`, which is where parameter-efficient fine-tuning such as
LoRA would hook in: inject the adapters into `vit`, make those two methods
speak of the adapters alone, and merge them into the weights before storing.
"""

import os
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn

from .recurrent import BiLSTMSumBlock, lengths_to_mask


def load_pretrained_vit(model_name: str, token: str | None = None) -> nn.Module:
    """A pre-trained MuSViT encoder, e.g. 'PRAIG/musvit', as a plain ViTModel.

    Loaded as `ViTModel` as the model card prescribes: `AutoModel` would give
    the ViT-MAE it was trained as, which randomly masks 70% of the patches.
    The MuSViT models are gated, so this needs a Hugging Face token of an
    account that accepted their terms, given or in `HF_TOKEN`.
    """
    from transformers import ViTModel

    print(f"[Zeus]: Loading the pre-trained backbone '{model_name}'...")
    # Typed as the model alone, though `output_loading_info` makes it a pair.
    loaded: Any = ViTModel.from_pretrained(
        model_name,
        token=token or os.environ.get("HF_TOKEN"),
        add_pooling_layer=False,  # the MAE checkpoint has no pooler, and none is used
        output_loading_info=True,
    )
    model, loading_info = loaded

    # Anything missing would be silently initialized at random.
    missing = [key for key in loading_info["missing_keys"] if not key.startswith("pooler.")]
    if missing or loading_info["mismatched_keys"]:
        raise RuntimeError(
            f"'{model_name}' did not load cleanly into a ViTModel. Missing weights: "
            + f"{missing}. Mismatched weights: {loading_info['mismatched_keys']}."
        )
    return model.eval()


def build_vit(vit_config: dict[str, Any]) -> nn.Module:
    """A ViTModel of the given configuration with untrained weights, for a
    snapshot whose weights replace them anyway. Nothing is downloaded."""
    from transformers import ViTConfig, ViTModel

    return ViTModel(ViTConfig.from_dict(vit_config), add_pooling_layer=False).eval()


class MusvitBackbone(nn.Module):
    """The ViT, applied to stave bands, frozen or trainable."""

    def __init__(self, vit: nn.Module, height: int, width: int):
        super().__init__()
        self.vit = vit
        config: Any = vit.config
        self.patch_size: int = config.patch_size
        self.hidden_size: int = config.hidden_size
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"The stave band ({width}x{height}) must be a whole number of "
                + f"{self.patch_size} px patches high and wide."
            )
        self.height = height
        self.width = width
        self.patch_rows = height // self.patch_size
        self.patch_columns = width // self.patch_size

        self.bf16 = False
        """Run the ViT in bfloat16 autocast: much faster and lighter on
        Ampere and newer GPUs, slightly less precise. Set per run."""

        self.trainable = False
        self.set_trainable(False)

    def set_trainable(self, trainable: bool) -> None:
        """Freezes or unfreezes the backbone. While frozen, it runs without
        gradients and stays in eval mode even when the model trains."""
        self.trainable = trainable
        for parameter in self.vit.parameters():
            parameter.requires_grad_(trainable)
        self.train(self.training)

    def trainable_parameters(self) -> list[nn.Parameter]:
        """The parameters that fine-tuning the backbone trains."""
        return list(self.vit.parameters())

    def train(self, mode: bool = True) -> "MusvitBackbone":
        super().train(mode)
        if not self.trainable:
            self.vit.eval()
        return self

    def forward(self, bands: torch.Tensor) -> torch.Tensor:
        """
        :param bands: (B, 3, height, width) stave bands in [0, 1], unnormalized.
        :returns: (B, patch_rows, patch_columns, hidden_size) patch features, in float32.
        """
        if tuple(bands.shape[-2:]) != (self.height, self.width):
            raise ValueError(
                f"Expected stave bands of {self.width}x{self.height}, "
                + f"got {bands.shape[-1]}x{bands.shape[-2]}."
            )
        autocast = (
            torch.autocast(bands.device.type, dtype=torch.bfloat16) if self.bf16 else nullcontext()
        )
        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()), autocast:
            hidden = self.vit(bands, interpolate_pos_encoding=True).last_hidden_state
        patches = hidden.float()[:, 1:, :]  # without [CLS]
        return patches.reshape(patches.shape[0], self.patch_rows, self.patch_columns, -1)


class MusvitEncoder(nn.Module):
    """The backbone, then a projection and a bidirectional LSTM adapting its
    features to the decoder."""

    def __init__(self, backbone: MusvitBackbone, dim: int, dropout: float):
        super().__init__()
        self.dim = dim
        musvit_dim = backbone.hidden_size * backbone.patch_rows

        self.proj = nn.Sequential(
            nn.Linear(musvit_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )
        self.lstm = BiLSTMSumBlock(in_dim=dim, out_dim=dim, dropout=dropout, residual=False)
        self.layer_norm = nn.LayerNorm(dim)
        self.backbone = backbone

    def forward(
        self, bands: torch.Tensor, widths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        :param bands: (B, 3, height, width) stave bands in [0, 1].
        :param widths: (B,) band widths, all equal to the backbone's width.
        :returns: (B, patch_columns, dim) encoder outputs and the (B, T) mask
            of valid timesteps.
        """
        grid = self.backbone(bands)  # (B, rows, columns, D)
        # one timestep per patch column, its rows concatenated: (B, columns, rows * D)
        features = grid.transpose(1, 2).flatten(2)

        columns = widths.cpu() // self.backbone.patch_size if widths is not None else None
        projected = self.proj(features)
        context = self.layer_norm(self.lstm(projected, columns) + projected)

        mask = (
            lengths_to_mask(columns, context.shape[1], context.device)
            if columns is not None
            else None
        )
        return context, mask
