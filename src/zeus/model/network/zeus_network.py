import torch
import torch.nn as nn

from .cnn_encoder import CnnEncoder
from .decoder import ZeusDecoder
from .musvit_encoder import MusvitBackbone, MusvitEncoder


class ZeusNetwork(nn.Module):
    """An encoder and the decoder: images in, token logits or tokens out."""

    def __init__(self, encoder: CnnEncoder | MusvitEncoder, decoder: ZeusDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    @property
    def backbone(self) -> MusvitBackbone | None:
        """The pre-trained backbone of the `musvit` encoder, or None."""
        return self.encoder.backbone if isinstance(self.encoder, MusvitEncoder) else None

    def forward(
        self, images: torch.Tensor, widths: torch.Tensor, decoder_inputs: torch.Tensor
    ) -> torch.Tensor:
        """Teacher-forced (B, L, vocab_size) logits, for training."""
        context, context_mask = self.encoder(images, widths)
        return self.decoder(context, decoder_inputs, context_mask=context_mask)

    @torch.inference_mode()
    def generate(self, images: torch.Tensor, widths: torch.Tensor, max_length: int) -> torch.Tensor:
        """Greedily decoded (B, steps) tokens, for inference."""
        context, context_mask = self.encoder(images, widths)
        return self.decoder.generate(context, max_length=max_length, context_mask=context_mask)
