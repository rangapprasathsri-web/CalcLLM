import torch
import torch.nn as nn


# -----------------------------
# Configuration
# -----------------------------

EMBEDDING_DIM = 64
HIDDEN_DIM = 256


# -----------------------------
# Feed-Forward Network
# -----------------------------

class FeedForward(nn.Module):

    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()

        self.network = nn.Sequential(

            # Expand
            nn.Linear(
                embedding_dim,
                hidden_dim
            ),

            # Non-linearity
            nn.GELU(),

            # Compress
            nn.Linear(
                hidden_dim,
                embedding_dim
            )
        )

    def forward(self, x):

        return self.network(x)


# -----------------------------
# Test
# -----------------------------

if __name__ == "__main__":

    # Simulated input
    x = torch.randn(
        1,
        6,
        EMBEDDING_DIM
    )

    # Create Feed-Forward Network
    feed_forward = FeedForward(
        EMBEDDING_DIM,
        HIDDEN_DIM
    )

    # Forward pass
    output = feed_forward(x)

    print("Input shape:")
    print(x.shape)

    print("\nHidden dimension:")
    print(HIDDEN_DIM)

    print("\nOutput shape:")
    print(output.shape)