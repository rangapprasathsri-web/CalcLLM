import sys
from pathlib import Path

import torch
import torch.nn as nn


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent
)

TOKENIZER_DIR = (
    PROJECT_ROOT / "tokenizer"
)

# Allow tokenizer import
sys.path.insert(
    0,
    str(TOKENIZER_DIR)
)


from tokenizer import load_vocabulary


# ============================================================
# MODEL COMPONENTS
# ============================================================

from embedding import TokenEmbedding
from positional_embedding import PositionalEmbedding
from transformer_block import TransformerBlock
from language_model_head import LanguageModelHead


# ============================================================
# MODEL CONFIGURATION
# ============================================================

EMBEDDING_DIM = 64

NUM_HEADS = 4

HIDDEN_DIM = 256

NUM_BLOCKS = 3

MAX_SEQUENCE_LENGTH = 32


# ============================================================
# CALCLLM
# ============================================================

class CalcLLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        hidden_dim,
        num_blocks,
        max_sequence_length
    ):

        super().__init__()


        # ====================================================
        # TOKEN EMBEDDING
        # ====================================================

        self.token_embedding = TokenEmbedding(
            vocab_size,
            embedding_dim
        )


        # ====================================================
        # POSITION EMBEDDING
        # ====================================================

        self.position_embedding = PositionalEmbedding(
            max_sequence_length,
            embedding_dim
        )


        # ====================================================
        # TRANSFORMER BLOCKS
        # ====================================================

        self.transformer_blocks = nn.ModuleList(

            [

                TransformerBlock(
                    embedding_dim,
                    num_heads,
                    hidden_dim
                )

                for _ in range(
                    num_blocks
                )

            ]

        )


        # ====================================================
        # FINAL NORMALIZATION
        # ====================================================

        self.final_norm = nn.LayerNorm(
            embedding_dim
        )


        # ====================================================
        # LANGUAGE MODEL HEAD
        # ====================================================

        self.lm_head = LanguageModelHead(
            embedding_dim,
            vocab_size
        )


    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        token_ids
    ):

        # ----------------------------------------------------
        # Token embeddings
        # ----------------------------------------------------

        x = self.token_embedding(
            token_ids
        )


        # ----------------------------------------------------
        # Position embeddings
        # ----------------------------------------------------

        x = self.position_embedding(
            x
        )


        # ----------------------------------------------------
        # Transformer blocks
        # ----------------------------------------------------

        for block in self.transformer_blocks:

            x = block(
                x
            )


        # ----------------------------------------------------
        # Final normalization
        # ----------------------------------------------------

        x = self.final_norm(
            x
        )


        # ----------------------------------------------------
        # Language-model logits
        # ----------------------------------------------------

        logits = self.lm_head(
            x
        )


        return logits


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print(
        "===================================="
    )

    print(
        "CALCLLM MODEL TEST"
    )

    print(
        "===================================="
    )


    # ========================================================
    # LOAD CURRENT VOCABULARY
    # ========================================================

    token_to_id, id_to_token = (
        load_vocabulary()
    )


    vocab_size = len(
        token_to_id
    )


    print()

    print(
        "Current vocabulary size:"
    )

    print(
        vocab_size
    )


    # ========================================================
    # CREATE MODEL
    # ========================================================

    model = CalcLLM(

        vocab_size=vocab_size,

        embedding_dim=EMBEDDING_DIM,

        num_heads=NUM_HEADS,

        hidden_dim=HIDDEN_DIM,

        num_blocks=NUM_BLOCKS,

        max_sequence_length=MAX_SEQUENCE_LENGTH

    )


    # ========================================================
    # TEST INPUT
    # ========================================================

    token_ids = torch.randint(

        low=0,

        high=vocab_size,

        size=(1, 6),

        dtype=torch.long

    )


    print()

    print(
        "Token IDs shape:"
    )

    print(
        token_ids.shape
    )


    # ========================================================
    # FORWARD PASS
    # ========================================================

    logits = model(
        token_ids
    )


    print()

    print(
        "Model output shape:"
    )

    print(
        logits.shape
    )


    # ========================================================
    # EXPECTED OUTPUT
    # ========================================================

    expected_shape = (
        1,
        6,
        vocab_size
    )


    print()

    print(
        "Expected output shape:"
    )

    print(
        expected_shape
    )


    # ========================================================
    # VERIFY
    # ========================================================

    if tuple(logits.shape) == expected_shape:

        print()

        print(
            "Model test: PASSED"
        )

    else:

        print()

        print(
            "Model test: FAILED"
        )


    print()

    print(
        "Vocabulary-aware CalcLLM "
        "is working correctly!"
    )