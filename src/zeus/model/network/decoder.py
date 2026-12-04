"""The autoregressive decoder, shared by both encoders."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """Additive attention over the encoder outputs, queried by the previous
    decoder state."""

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int):
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_dim, attention_dim, bias=True)
        # queried by the concatenated (h, c) state
        self.decoder_proj = nn.Linear(decoder_dim * 2, attention_dim, bias=True)
        self.score_proj = nn.Linear(attention_dim, 1, bias=True)

    def project_encoder(self, encoder_outputs: torch.Tensor) -> torch.Tensor:
        """Projects encoder outputs once per sequence, instead of at every decoding step."""
        return self.encoder_proj(encoder_outputs)

    def forward(
        self,
        encoder_outputs: torch.Tensor,
        encoder_proj: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The (B, encoder_dim) context vector for the (h, c) state, each (B, decoder_dim)."""
        query = self.decoder_proj(torch.cat(state, dim=-1)).unsqueeze(1)  # (B, 1, attention_dim)
        scores = self.score_proj(torch.tanh(encoder_proj + query)).squeeze(-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)


class ZeusDecoder(nn.Module):
    """A single-layer LSTM decoder with Bahdanau attention, emitting one token
    per step. All the model's dropout is in the encoder."""

    def __init__(self, vocab_size: int, dim: int, bos_idx: int, eos_idx: int, pad_idx: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=pad_idx)
        self.attention = BahdanauAttention(encoder_dim=dim, decoder_dim=dim, attention_dim=dim)
        # input: [embedded token; attention context]
        self.lstm_cell = nn.LSTMCell(input_size=dim * 2, hidden_size=dim)
        self.fc_out = nn.Linear(dim, vocab_size)

    def initial_state(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros(context.shape[0], self.dim, device=context.device, dtype=context.dtype)
        return zeros, zeros.clone()

    def forward(
        self,
        context: torch.Tensor,
        decoder_inputs: torch.Tensor,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced decoding, for training.

        :param context: (B, T, dim) encoder outputs.
        :param decoder_inputs: (B, L) input tokens, starting with BOS.
        :param context_mask: (B, T), True at the encoder's valid timesteps.
        :returns: (B, L, vocab_size) logits.
        """
        embedded = self.embedding(decoder_inputs)  # (B, L, dim)
        encoder_proj = self.attention.project_encoder(context)
        h, c = self.initial_state(context)

        outputs = []
        for t in range(decoder_inputs.shape[1]):
            attended = self.attention(context, encoder_proj, (h, c), mask=context_mask)
            h, c = self.lstm_cell(torch.cat([embedded[:, t, :], attended], dim=-1), (h, c))
            outputs.append(h)

        return self.fc_out(torch.stack(outputs, dim=1))

    @torch.inference_mode()
    def generate(
        self,
        context: torch.Tensor,
        max_length: int,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Greedy decoding, for inference.

        :returns: (B, steps) predicted tokens, at most `max_length` steps.
            A sequence ends with its first EOS and is padded after it.
        """
        batch_size = context.shape[0]
        encoder_proj = self.attention.project_encoder(context)
        token = torch.full((batch_size,), self.bos_idx, dtype=torch.long, device=context.device)
        h, c = self.initial_state(context)

        predictions = []
        is_finished = torch.zeros(batch_size, dtype=torch.bool, device=context.device)
        for step in range(max_length):
            attended = self.attention(context, encoder_proj, (h, c), mask=context_mask)
            h, c = self.lstm_cell(torch.cat([self.embedding(token), attended], dim=-1), (h, c))
            next_token = torch.argmax(self.fc_out(h), dim=-1)

            padding = torch.full_like(next_token, self.pad_idx)
            predictions.append(torch.where(is_finished, padding, next_token))

            is_finished = is_finished | (next_token == self.eos_idx)
            # Checking on the CPU waits for the GPU, so it is done only every
            # few steps; the extra steps only add padding.
            if step % 8 == 7 and is_finished.all():
                break
            token = torch.where(is_finished, padding, next_token)

        if not predictions:
            return torch.empty((batch_size, 0), dtype=torch.long, device=context.device)
        return torch.stack(predictions, dim=1)
