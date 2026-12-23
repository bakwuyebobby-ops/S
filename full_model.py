
"""
S FOUNDATION MODEL
PHASE 7 — FULL MODEL ARCHITECTURE

Includes:
- Official Phase 7 architecture specification
- Executable experimental transformer
- Causal multi-head self-attention
- Learned positional embeddings
- GELU feed-forward network
- Residual connections
- Layer normalization
- Language-model output head

IMPORTANT:
The official Phase 7 configuration is a specification.
It is NOT safe or practical to instantiate on ordinary hardware.

The experimental configuration is for development only.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. OFFICIAL PHASE 7 CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class Phase7Config:

    hidden_width: int = 1_000_000
    attention_heads: int = 1_000
    transformer_layers: int = 1_000

    context_length: int = 1_000_000_000
    feedforward_width: int = 1_000_000_000

    vocabulary_size: int = 1_000

    dropout: float = 0.0


PHASE7_CONFIG = Phase7Config()


# ============================================================
# 2. EXPERIMENTAL DEVELOPMENT CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ExperimentalConfig:

    hidden_width: int = 128
    attention_heads: int = 4
    transformer_layers: int = 2

    context_length: int = 256
    feedforward_width: int = 512

    vocabulary_size: int = 1_000

    dropout: float = 0.1


EXPERIMENTAL_CONFIG = ExperimentalConfig()


# ============================================================
# 3. CONFIGURATION VALIDATION
# ============================================================

def validate_config(config):

    if config.hidden_width <= 0:
        raise ValueError("Hidden width must be positive.")

    if config.attention_heads <= 0:
        raise ValueError("Attention heads must be positive.")

    if config.hidden_width % config.attention_heads != 0:
        raise ValueError(
            "Hidden width must be divisible by attention heads."
        )

    if config.transformer_layers <= 0:
        raise ValueError("Transformer layers must be positive.")

    if config.context_length <= 0:
        raise ValueError("Context length must be positive.")

    if config.feedforward_width <= 0:
        raise ValueError("Feedforward width must be positive.")

    if config.vocabulary_size <= 0:
        raise ValueError("Vocabulary size must be positive.")

    if not 0.0 <= config.dropout < 1.0:
        raise ValueError("Dropout must be between 0 and 1.")

    return True


# ============================================================
# 4. CAUSAL MULTI-HEAD SELF-ATTENTION
# ============================================================

class CausalSelfAttention(nn.Module):

    def __init__(self, config):

        super().__init__()

        validate_config(config)

        self.hidden_width = config.hidden_width
        self.heads = config.attention_heads

        self.head_dimension = (
            config.hidden_width // config.attention_heads
        )

        self.query = nn.Linear(
            config.hidden_width,
            config.hidden_width,
            bias=False
        )

        self.key = nn.Linear(
            config.hidden_width,
            config.hidden_width,
            bias=False
        )

        self.value = nn.Linear(
            config.hidden_width,
            config.hidden_width,
            bias=False
        )

        self.output = nn.Linear(
            config.hidden_width,
            config.hidden_width,
            bias=False
        )

        self.dropout = config.dropout

    def forward(self, x):

        batch, sequence, width = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.view(
            batch,
            sequence,
            self.heads,
            self.head_dimension
        ).transpose(1, 2)

        k = k.view(
            batch,
            sequence,
            self.heads,
            self.head_dimension
        ).transpose(1, 2)

        v = v.view(
            batch,
            sequence,
            self.heads,
            self.head_dimension
        ).transpose(1, 2)

        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )

        attention = attention.transpose(1, 2).contiguous()

        attention = attention.view(
            batch,
            sequence,
            width
        )

        return self.output(attention)


# ============================================================
# 5. FEED-FORWARD NETWORK
# ============================================================

class FeedForward(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.input_projection = nn.Linear(
            config.hidden_width,
            config.feedforward_width
        )

        self.output_projection = nn.Linear(
            config.feedforward_width,
            config.hidden_width
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):

        x = self.input_projection(x)

        x = F.gelu(x)

        x = self.dropout(x)

        x = self.output_projection(x)

        return self.dropout(x)


# ============================================================
# 6. TRANSFORMER DECODER BLOCK
# ============================================================

class TransformerBlock(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.attention_norm = nn.LayerNorm(
            config.hidden_width
        )

        self.attention = CausalSelfAttention(config)

        self.feedforward_norm = nn.LayerNorm(
            config.hidden_width
        )

        self.feedforward = FeedForward(config)

    def forward(self, x):

        x = x + self.attention(
            self.attention_norm(x)
        )

        x = x + self.feedforward(
            self.feedforward_norm(x)
        )

        return x


# ============================================================
# 7. S FOUNDATION LANGUAGE MODEL
# ============================================================

class SFoundationModel(nn.Module):

    def __init__(self, config=EXPERIMENTAL_CONFIG):

        super().__init__()

        validate_config(config)

        # Safety limit: prevents accidental construction
        # of the enormous official Phase 7 architecture.
        estimated_parameters = estimate_parameters(config)

        if estimated_parameters > 100_000_000:

            raise MemoryError(
                "This configuration exceeds the development "
                "model safety limit. The official Phase 7 "
                "architecture is a specification, not a "
                "hardware-ready model."
            )

        self.config = config

        # Token embeddings
        self.token_embeddings = nn.Embedding(
            config.vocabulary_size,
            config.hidden_width
        )

        # Learned positional embeddings
        self.position_embeddings = nn.Embedding(
            config.context_length,
            config.hidden_width
        )

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.transformer_layers)
        ])

        # Final normalization
        self.final_norm = nn.LayerNorm(
            config.hidden_width
        )

        # Untied language-model output projection
        self.output_head = nn.Linear(
            config.hidden_width,
            config.vocabulary_size,
            bias=False
        )

        self.dropout = nn.Dropout(config.dropout)

        self.apply(self._initialize_weights)

    # --------------------------------------------------------
    # WEIGHT INITIALIZATION
    # --------------------------------------------------------

    def _initialize_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    # --------------------------------------------------------
    # FORWARD PASS
    # --------------------------------------------------------

    def forward(self, input_ids):

        if input_ids.ndim != 2:
            raise ValueError(
                "Input must have shape [batch, sequence]."
            )

        batch, sequence = input_ids.shape

        if sequence > self.config.context_length:
            raise ValueError(
                "Input exceeds the configured context length."
            )

        positions = torch.arange(
            sequence,
            device=input_ids.device
        )

        token_vectors = self.token_embeddings(input_ids)

        position_vectors = self.position_embeddings(
            positions
        )

        x = token_vectors + position_vectors

        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        logits = self.output_head(x)

        return logits


# ============================================================
# 8. PARAMETER ESTIMATION
# ============================================================

def estimate_parameters(config):

    d = config.hidden_width
    f = config.feedforward_width
    v = config.vocabulary_size
    c = config.context_length
    layers = config.transformer_layers

    # Attention: Q, K, V and output projections
    attention = 4 * d * d

    # Feed-forward weights and biases
    feedforward = (
        2 * d * f
        + f
        + d
    )

    # Two LayerNorm modules per transformer block
    normalization = 4 * d

    per_layer = (
        attention
        + feedforward
        + normalization
    )

    # Embeddings and output head
    token_embeddings = v * d
    positional_embeddings = c * d
    output_projection = d * v

    # Final LayerNorm
    final_normalization = 2 * d

    total = (
        layers * per_layer
        + token_embeddings
        + positional_embeddings
        + output_projection
        + final_normalization
    )

    return total


# ============================================================
# 9. MODEL CREATION
# ============================================================

def create_experimental_model():

    model = SFoundationModel(
        config=EXPERIMENTAL_CONFIG
    )

    return model


# ============================================================
# 10. MODEL INFORMATION
# ============================================================

def model_information(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "model": "S Foundation Model",
        "configuration": "Experimental",
        "parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "layers": model.config.transformer_layers,
        "hidden_width": model.config.hidden_width,
        "attention_heads": model.config.attention_heads,
        "context_length": model.config.context_length,
        "vocabulary_size": model.config.vocabulary_size
    }


# ============================================================
# 11. DEVELOPMENT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    print("S FOUNDATION MODEL")
    print("Full model architecture loaded.")

    print("\nOfficial Phase 7 specification:")
    print(PHASE7_CONFIG)

    print("\nCreating experimental model...")

    model = create_experimental_model()

    information = model_information(model)

    print("\nModel information:")

    for key, value in information.items():
        print(f"{key}: {value}")

    print("\nRunning a development forward pass...")

    sample_input = torch.randint(
        low=0,
        high=EXPERIMENTAL_CONFIG.vocabulary_size,
        size=(1, 16)
    )

    with torch.no_grad():

        output = model(sample_input)

    print("Input shape:", tuple(sample_input.shape))
    print("Output shape:", tuple(output.shape))

    print("\nExperimental forward pass completed.")
    print("Full Phase 7 training has NOT started.")
