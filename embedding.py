import torch
import torch.nn as nn


# -----------------------------
# Model configuration
# -----------------------------

VOCAB_SIZE = 975
EMBEDDING_DIM = 64


# -----------------------------
# Embedding Layer
# -----------------------------

class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

    def forward(self, token_ids):
        return self.embedding(token_ids)


# -----------------------------
# Test
# -----------------------------

if __name__ == "__main__":

    # Example token IDs from our tokenizer
    token_ids = torch.tensor([
        [949, 974, 812, 973, 759, 953]
    ])

    # Create embedding layer
    embedding_layer = TokenEmbedding(
        VOCAB_SIZE,
        EMBEDDING_DIM
    )

    # Convert token IDs → vectors
    embeddings = embedding_layer(token_ids)

    print("Token IDs:")
    print(token_ids)

    print("\nEmbedding shape:")
    print(embeddings.shape)

    print("\nEmbedding:")
    print(embeddings)
    