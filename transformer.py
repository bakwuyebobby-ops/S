
"""
S FOUNDATION MODEL — PHASE 7
Executable Transformer Components

Implements:
- Multi-head causal self-attention
- Query, Key and Value projections
- GELU feed-forward network
- Layer normalization
- Residual connections
- Transformer decoder blocks

IMPORTANT:
This implementation supports small experimental configurations.
It does not allocate or train the full Phase 7 model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Phase7Config:
    """Full Phase 7 architecture configuration."""

    hidden_width = 1_000_000
    attention_heads = 1_000
    transformer_layers = 1_000
    context_length = 1_000_000_000
    feedforward_width = 1_000_000_000
    vocab_size = 1_000
    head_dimension = 1_000

    activation = "GELU"
    dropout = 0.0


class ExperimentalConfig:
    """
    Small configuration for safely executing components.

    This is an experiment only.
    It does not replace Phase 7 specifications.
    """

    hidden_width = 128
    attention_heads = 4
    feedforward_width = 512
    context_length = 256
    dropout = 0.0


def validate_dimensions(hidden_width, attention_heads):

    if hidden_width <= 0 or attention_heads <= 0:
        raise ValueError("Dimensions must be positive.")

    if hidden_width % attention_heads != 0:
        raise ValueError(
            "Hidden width must be divisible by attention heads."
        )


class MultiHeadCausalAttention(nn.Module):

    def __init__(
        self,
        hidden_width,
        attention_heads,
        dropout=0.0,
        max_context=256,
    ):
        super().__init__()

        validate_dimensions(hidden_width, attention_heads)

        self.hidden_width = hidden_width
        self.attention_heads = attention_heads
        self.head_dimension = hidden_width // attention_heads

        self.q_projection = nn.Linear(
            hidden_width, hidden_width, bias=False
        )

        self.k_projection = nn.Linear(
            hidden_width, hidden_width, bias=False
        )

        self.v_projection = nn.Linear(
            hidden_width, hidden_width, bias=False
        )

        self.output_projection = nn.Linear(
            hidden_width, hidden_width, bias=False
        )

        self.attention_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(max_context, max_context, dtype=torch.bool)
            ),
            persistent=False,
        )

    def forward(self, x):

        batch, sequence, channels = x.shape

        if sequence > self.causal_mask.shape[0]:
            raise ValueError("Sequence exceeds experimental context.")

        q = self.q_projection(x)
        k = self.k_projection(x)
        v = self.v_projection(x)

        q = q.view(
            batch, sequence, self.attention_heads, self.head_dimension
        ).transpose(1, 2)

        k = k.view(
            batch, sequence, self.attention_heads, self.head_dimension
        ).transpose(1, 2)

        v = v.view(
            batch, sequence, self.attention_heads, self.head_dimension
        ).transpose(1, 2)

        scores = torch.matmul(
            q, k.transpose(-2, -1)
        ) / (self.head_dimension ** 0.5)

        mask = self.causal_mask[:sequence, :sequence]

        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min
        )

        weights = F.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)

        output = torch.matmul(weights, v)

        output = output.transpose(1, 2).contiguous()
        output = output.view(batch, sequence, channels)

        return self.output_projection(output)


class FeedForwardNetwork(nn.Module):

    def __init__(self, hidden_width, feedforward_width, dropout=0.0):
        super().__init__()

        self.input_projection = nn.Linear(
            hidden_width, feedforward_width
        )

        self.output_projection = nn.Linear(
            feedforward_width, hidden_width
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        x = self.input_projection(x)
        x = F.gelu(x)
        x = self.output_projection(x)

        return self.dropout(x)


class TransformerDecoderBlock(nn.Module):

    def __init__(
        self,
        hidden_width,
        attention_heads,
        feedforward_width,
        dropout=0.0,
        max_context=256,
    ):
        super().__init__()

        self.attention_norm = nn.LayerNorm(hidden_width)

        self.attention = MultiHeadCausalAttention(
            hidden_width=hidden_width,
            attention_heads=attention_heads,
            dropout=dropout,
            max_context=max_context,
        )

        self.feedforward_norm = nn.LayerNorm(hidden_width)

        self.feedforward = FeedForwardNetwork(
            hidden_width=hidden_width,
            feedforward_width=feedforward_width,
            dropout=dropout,
        )

    def forward(self, x):

        x = x + self.attention(
            self.attention_norm(x)
        )

        x = x + self.feedforward(
            self.feedforward_norm(x)
        )

        return x


class ExperimentalTransformer(nn.Module):
    """
    Small executable transformer for component experiments.

    Never instantiate the full Phase 7 configuration here.
    """

    def __init__(self, config=ExperimentalConfig):
        super().__init__()

        validate_dimensions(
            config.hidden_width,
            config.attention_heads
        )

        self.token_embedding = nn.Embedding(
            1000, config.hidden_width
        )

        self.position_embedding = nn.Embedding(
            config.context_length, config.hidden_width
        )

        self.block = TransformerDecoderBlock(
            hidden_width=config.hidden_width,
            attention_heads=config.attention_heads,
            feedforward_width=config.feedforward_width,
            dropout=config.dropout,
            max_context=config.context_length,
        )

        self.final_norm = nn.LayerNorm(config.hidden_width)

    def forward(self, token_ids):

        batch, sequence = token_ids.shape

        if sequence > self.position_embedding.num_embeddings:
            raise ValueError("Input exceeds configured context length.")

        positions = torch.arange(
            sequence, device=token_ids.device
        )

        x = (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
        )

        x = self.block(x)
        x = self.final_norm(x)

        return x


if __name__ == "__main__":

    print("S FOUNDATION MODEL — PHASE 7")
    print("Transformer components: IMPLEMENTED")
    print("Full Phase 7 weights allocated: NO")
    print("Training started: NO")

    print("\nFull Phase 7 configuration:")
    print("Hidden width:", Phase7Config.hidden_width)
    print("Attention heads:", Phase7Config.attention_heads)
    print("Transformer layers:", Phase7Config.transformer_layers)
    print("Context length:", Phase7Config.context_length)
    print("Feed-forward width:", Phase7Config.feedforward_width)

    print("\nExperimental configuration:")
    print("Hidden width:", ExperimentalConfig.hidden_width)
    print("Attention heads:", ExperimentalConfig.attention_heads)
    print("Feed-forward width:", ExperimentalConfig.feedforward_width)
