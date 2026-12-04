"""Recurrent building blocks shared by both encoders."""

import torch
import torch.nn as nn


def lengths_to_mask(lengths: torch.Tensor, max_len: int, device: torch.device) -> torch.Tensor:
    """(B,) lengths -> (B, max_len) bool mask on `device`, True at valid timesteps."""
    lengths = lengths.to(device, non_blocking=True)
    return torch.arange(max_len, device=device)[None, :] < lengths[:, None]


class BiLSTMSumBlock(nn.Module):
    """A bidirectional LSTM whose two directions are summed, Keras'
    `merge_mode='sum'`, with dropout and an optional residual connection."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2, residual: bool = False):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, out_dim, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.residual = residual

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is None:
            out, _ = self.lstm(x)  # (B, T, 2 * out_dim)
        else:
            # Packing keeps the backward direction from reading the batch
            # padding first. It needs the lengths on the CPU; keeping them
            # there avoids waiting for the GPU.
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.shape[1]
            )
        forward, backward = out.chunk(2, dim=-1)
        summed = self.dropout(forward + backward)  # (B, T, out_dim)
        if self.residual:
            summed = summed + x
        return summed
