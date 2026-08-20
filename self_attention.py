import torch
import torch.nn as nn
import math


# -----------------------------
# Model configuration
# -----------------------------

EMBEDDING_DIM = 64


# -----------------------------
# Self-Attention
# -----------------------------

class SelfAttention(nn.Module):

    def __init__(self, embedding_dim):
        super().__init__()

        self.embedding_dim = embedding_dim

        # Query, Key and Value projections
        self.query = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.key = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.value = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):

        # x shape:
        # [batch_size, sequence_length, embedding_dim]

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate attention scores
        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        # Scale scores
        scores = scores / math.sqrt(self.embedding_dim)

        # Convert scores into probabilities
        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # Weighted combination of values
        output = torch.matmul(
            attention_weights,
            V
        )

        return output, attention_weights


# -----------------------------
# Test
# -----------------------------

if __name__ == "__main__":

    # Simulate positional embedding output
    x = torch.randn(
        1,
        6,
        EMBEDDING_DIM
    )

    attention = SelfAttention(
        EMBEDDING_DIM
    )

    output, weights = attention(x)

    print("Input shape:")
    print(x.shape)

    print("\nAttention weights shape:")
    print(weights.shape)

    print("\nOutput shape:")
    print(output.shape)

    print("\nAttention weights:")
    print(weights)

    print("\nAttention output:")
    print(output)