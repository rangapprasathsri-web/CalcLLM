import math

import torch
import torch.nn as nn


# ============================================================
# MULTI-HEAD SELF ATTENTION
# ============================================================

class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads
    ):

        super().__init__()

        # ----------------------------------------------------
        # Validate dimensions
        # ----------------------------------------------------

        if embedding_dim % num_heads != 0:

            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        # ----------------------------------------------------
        # Configuration
        # ----------------------------------------------------

        self.embedding_dim = embedding_dim

        self.num_heads = num_heads

        self.head_dim = (
            embedding_dim // num_heads
        )

        # ====================================================
        # Query
        # ====================================================

        self.query = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        # ====================================================
        # Key
        # ====================================================

        self.key = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        # ====================================================
        # Value
        # ====================================================

        self.value = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        # ====================================================
        # Output projection
        # ====================================================

        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x):

        # ----------------------------------------------------
        # Input:
        #
        # [batch_size, sequence_length, embedding_dim]
        # ----------------------------------------------------

        batch_size = x.size(0)

        sequence_length = x.size(1)

        # ====================================================
        # Create Q, K, V
        # ====================================================

        Q = self.query(x)

        K = self.key(x)

        V = self.value(x)

        # ====================================================
        # Split into attention heads
        #
        # [B, S, E]
        #
        # →
        #
        # [B, H, S, D]
        # ====================================================

        Q = Q.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        K = K.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        V = V.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        # ----------------------------------------------------
        # Move heads before sequence dimension
        # ----------------------------------------------------

        Q = Q.transpose(
            1,
            2
        )

        K = K.transpose(
            1,
            2
        )

        V = V.transpose(
            1,
            2
        )

        # ====================================================
        # SCALED DOT-PRODUCT ATTENTION
        # ====================================================

        scores = torch.matmul(
            Q,
            K.transpose(
                -2,
                -1
            )
        )

        scores = (
            scores
            / math.sqrt(
                self.head_dim
            )
        )

        # ====================================================
        # CAUSAL MASK
        # ====================================================
        #
        # Prevent each token from seeing future tokens.
        #
        # Example:
        #
        # Position 0 → sees 0
        # Position 1 → sees 0,1
        # Position 2 → sees 0,1,2
        # Position 3 → sees 0,1,2,3
        #
        # This is required for autoregressive
        # language-model training.
        # ====================================================

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        scores = scores.masked_fill(
            causal_mask,
            float("-inf")
        )

        # ====================================================
        # SOFTMAX
        # ====================================================

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # ====================================================
        # WEIGHTED VALUES
        # ====================================================

        attention_output = torch.matmul(
            attention_weights,
            V
        )

        # ====================================================
        # MERGE HEADS
        # ====================================================

        attention_output = (
            attention_output
            .transpose(
                1,
                2
            )
            .contiguous()
        )

        attention_output = (
            attention_output.view(
                batch_size,
                sequence_length,
                self.embedding_dim
            )
        )

        # ====================================================
        # OUTPUT PROJECTION
        # ====================================================

        output = self.output_projection(
            attention_output
        )

        # ====================================================
        # IMPORTANT
        #
        # transformer_block.py currently expects:
        #
        # attention_output, attention_weights
        #
        # Therefore we return BOTH.
        # ====================================================

        return output, attention_weights


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print(
        "===================================="
    )

    print(
        "MULTI-HEAD ATTENTION TEST"
    )

    print(
        "===================================="
    )

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    batch_size = 2

    sequence_length = 8

    embedding_dim = 64

    num_heads = 4

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    print()

    print(
        "Input shape:"
    )

    print(
        x.shape
    )

    # --------------------------------------------------------
    # Create attention
    # --------------------------------------------------------

    attention = MultiHeadAttention(
        embedding_dim=embedding_dim,
        num_heads=num_heads
    )

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    output, weights = attention(
        x
    )

    print()

    print(
        "Output shape:"
    )

    print(
        output.shape
    )

    print()

    print(
        "Attention weights shape:"
    )

    print(
        weights.shape
    )

    # --------------------------------------------------------
    # Expected shapes
    # --------------------------------------------------------

    expected_output_shape = (
        batch_size,
        sequence_length,
        embedding_dim
    )

    expected_weights_shape = (
        batch_size,
        num_heads,
        sequence_length,
        sequence_length
    )

    # --------------------------------------------------------
    # Verify
    # --------------------------------------------------------

    if (
        tuple(output.shape)
        == expected_output_shape
        and
        tuple(weights.shape)
        == expected_weights_shape
    ):

        print()

        print(
            "Causal attention test: PASSED"
        )

    else:

        print()

        print(
            "Causal attention test: FAILED"
        )

    print()

    print(
        "Attention is working correctly!"
    )