import torch
import torch.nn as nn


# -----------------------------
# Model configuration
# -----------------------------

CONTEXT_LENGTH = 32
EMBEDDING_DIM = 64


# -----------------------------
# Positional Embedding
# -----------------------------

class PositionalEmbedding(nn.Module):

    def __init__(self, context_length, embedding_dim):
        super().__init__()

        self.position_embedding = nn.Embedding(
            num_embeddings=context_length,
            embedding_dim=embedding_dim
        )

    def forward(self, token_embeddings):

        # token_embeddings shape:
        # [batch_size, sequence_length, embedding_dim]

        batch_size, sequence_length, embedding_dim = token_embeddings.shape

        # Create positions:
        # [0, 1, 2, ..., sequence_length - 1]

        positions = torch.arange(
            sequence_length,
            device=token_embeddings.device
        )

        # Convert positions into vectors
        position_vectors = self.position_embedding(positions)

        # Add positional information
        output = token_embeddings + position_vectors

        return output


# -----------------------------
# Test
# -----------------------------

if __name__ == "__main__":

    # Example:
    # 1 question
    # 6 tokens
    # 64-dimensional embeddings

    token_embeddings = torch.randn(
        1,
        6,
        EMBEDDING_DIM
    )

    positional_embedding = PositionalEmbedding(
        CONTEXT_LENGTH,
        EMBEDDING_DIM
    )

    output = positional_embedding(token_embeddings)

    print("Input shape:")
    print(token_embeddings.shape)

    print("\nOutput shape:")
    print(output.shape)

    print("\nPositional embedding:")
    print(output)