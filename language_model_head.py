import torch
import torch.nn as nn


# --------------------------------
# Configuration
# --------------------------------

EMBEDDING_DIM = 64
VOCAB_SIZE = 975


# --------------------------------
# Language Model Head
# --------------------------------

class LanguageModelHead(nn.Module):

    def __init__(self, embedding_dim, vocab_size):
        super().__init__()

        self.linear = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, x):

        # Convert hidden representation
        # into vocabulary scores

        logits = self.linear(x)

        return logits


# --------------------------------
# Test
# --------------------------------

if __name__ == "__main__":

    # Simulated Transformer output
    x = torch.randn(
        1,
        6,
        EMBEDDING_DIM
    )

    # Create language model head
    head = LanguageModelHead(
        EMBEDDING_DIM,
        VOCAB_SIZE
    )

    # Forward pass
    logits = head(x)

    print("Input shape:")
    print(x.shape)

    print("\nVocabulary size:")
    print(VOCAB_SIZE)

    print("\nLogits shape:")
    print(logits.shape)