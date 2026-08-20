import torch
import torch.nn as nn

from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward


# --------------------------------
# Model Configuration
# --------------------------------

EMBEDDING_DIM = 64
NUM_HEADS = 4
HIDDEN_DIM = 256


# --------------------------------
# Transformer Block
# --------------------------------

class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim
    ):
        super().__init__()

        # Multi-Head Attention
        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads
        )

        # Feed-Forward Network
        self.feed_forward = FeedForward(
            embedding_dim,
            hidden_dim
        )

        # Layer Normalization
        self.norm1 = nn.LayerNorm(
            embedding_dim
        )

        self.norm2 = nn.LayerNorm(
            embedding_dim
        )

    def forward(self, x):

        # -------------------------
        # Attention
        # -------------------------

        attention_output, _ = self.attention(x)

        # Residual connection
        x = x + attention_output

        # Layer normalization
        x = self.norm1(x)

        # -------------------------
        # Feed Forward
        # -------------------------

        feed_forward_output = self.feed_forward(x)

        # Residual connection
        x = x + feed_forward_output

        # Layer normalization
        x = self.norm2(x)

        return x


# --------------------------------
# Test
# --------------------------------

if __name__ == "__main__":

    # Simulated input
    x = torch.randn(
        1,
        6,
        EMBEDDING_DIM
    )

    # Create Transformer Block
    block = TransformerBlock(
        EMBEDDING_DIM,
        NUM_HEADS,
        HIDDEN_DIM
    )

    # Forward pass
    output = block(x)

    print("Input shape:")
    print(x.shape)

    print("\nOutput shape:")
    print(output.shape)