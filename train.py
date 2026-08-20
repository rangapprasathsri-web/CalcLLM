import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "Data" / "data.txt"
TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
MODEL_DIR = PROJECT_ROOT / "model"

MODEL_FILE = (
    MODEL_DIR /
    "calc_llm_toolcall_trained.pt"
)


# ============================================================
# 2. IMPORT PATHS
# ============================================================

sys.path.insert(0, str(TOKENIZER_DIR))
sys.path.insert(0, str(MODEL_DIR))


from tokenizer import (
    tokenize,
    load_vocabulary,
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
)

from calc_llm import CalcLLM


# ============================================================
# 3. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 4. CONFIGURATION
# ============================================================

NUM_EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 3e-4

MAX_SEQUENCE_LENGTH = 32

EMBEDDING_DIM = 64
NUM_HEADS = 4
NUM_BLOCKS = 3
HIDDEN_DIM = 256


# ============================================================
# 5. HEADER
# ============================================================

print("====================================")
print("CALCLLM TOOL-CALL TRAINING")
print("====================================")

print()
print("Device:")
print(DEVICE)


# ============================================================
# 6. LOAD VOCABULARY
# ============================================================

token_to_id, id_to_token = load_vocabulary()

VOCAB_SIZE = len(token_to_id)

print()
print("Vocabulary size:")
print(VOCAB_SIZE)


PAD_ID = token_to_id[PAD_TOKEN]
UNK_ID = token_to_id[UNK_TOKEN]
BOS_ID = token_to_id[BOS_TOKEN]
EOS_ID = token_to_id[EOS_TOKEN]


# ============================================================
# 7. LOAD DATA
# ============================================================

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{DATA_FILE}"
    )


with open(
    DATA_FILE,
    "r",
    encoding="utf-8"
) as file:

    lines = [
        line.strip()
        for line in file
        if line.strip()
    ]


# ============================================================
# 8. DATA FORMAT
# ============================================================

def split_dataset_line(line):

    marker = " TOOL_CALL "

    if marker not in line:
        return None, None

    question, tool_call = line.split(
        marker,
        1
    )

    question = question.strip()
    tool_call = tool_call.strip()

    if not question or not tool_call:
        return None, None

    target = (
        "TOOL_CALL "
        + tool_call
    )

    return question, target


# ============================================================
# 9. SHUFFLE
# ============================================================

random.seed(42)
random.shuffle(lines)


# ============================================================
# 10. TRAIN / VALIDATION SPLIT
# ============================================================

split_index = int(
    len(lines) * 0.9
)

training_lines = lines[:split_index]
validation_lines = lines[split_index:]


print()
print("Total examples:")
print(len(lines))

print()
print("Training examples:")
print(len(training_lines))

print()
print("Validation examples:")
print(len(validation_lines))


# ============================================================
# 11. TOKEN → ID
# ============================================================

def tokens_to_ids(tokens):

    return [
        token_to_id.get(
            token,
            UNK_ID
        )
        for token in tokens
    ]


# ============================================================
# 12. DATASET
# ============================================================

class CalcDataset(Dataset):

    def __init__(self, lines):

        self.samples = []
        self.skipped = 0

        for line in lines:

            question, target = (
                split_dataset_line(line)
            )

            if question is None:
                self.skipped += 1
                continue

            question_ids = tokens_to_ids(
                tokenize(question)
            )

            target_ids = tokens_to_ids(
                tokenize(target)
            )

            # ------------------------------------------------
            # Sequence:
            #
            # <BOS> question
            # tool call calculator a op b end tool call
            # <EOS>
            #
            # The model receives the entire sequence.
            # Loss is calculated ONLY on the target section.
            # ------------------------------------------------

            ids = (
                [BOS_ID]
                + question_ids
                + target_ids
                + [EOS_ID]
            )

            # ------------------------------------------------
            # Ensure sequence fits
            # ------------------------------------------------

            ids = ids[
                :MAX_SEQUENCE_LENGTH
            ]

            if len(ids) < 2:
                self.skipped += 1
                continue

            x = ids[:-1]
            y = ids[1:]

            # ------------------------------------------------
            # Mask question portion
            #
            # The model should NOT be penalized for failing
            # to reproduce the question.
            # ------------------------------------------------

            prompt_length = (
                1 + len(question_ids)
            )

            ignore_count = min(
                prompt_length,
                len(y)
            )

            for i in range(ignore_count):
                y[i] = PAD_ID

            # ------------------------------------------------
            # Padding
            # ------------------------------------------------

            target_length = (
                MAX_SEQUENCE_LENGTH - 1
            )

            while len(x) < target_length:
                x.append(PAD_ID)
                y.append(PAD_ID)

            x_tensor = torch.tensor(
                x,
                dtype=torch.long
            )

            y_tensor = torch.tensor(
                y,
                dtype=torch.long
            )

            self.samples.append(
                (
                    x_tensor,
                    y_tensor
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


# ============================================================
# 13. DATASETS
# ============================================================

train_dataset = CalcDataset(
    training_lines
)

validation_dataset = CalcDataset(
    validation_lines
)


print()
print("Training tensors:")
print(len(train_dataset))

print()
print("Validation tensors:")
print(len(validation_dataset))

print()
print("Skipped training examples:")
print(train_dataset.skipped)

print()
print("Skipped validation examples:")
print(validation_dataset.skipped)


if len(train_dataset) == 0:
    raise RuntimeError(
        "Training dataset is empty."
    )

if len(validation_dataset) == 0:
    raise RuntimeError(
        "Validation dataset is empty."
    )


# ============================================================
# 14. DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 15. MODEL
# ============================================================

model = CalcLLM(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    num_heads=NUM_HEADS,
    hidden_dim=HIDDEN_DIM,
    num_blocks=NUM_BLOCKS,
    max_sequence_length=MAX_SEQUENCE_LENGTH
)

model = model.to(DEVICE)


print()
print("Model created successfully.")


# ============================================================
# 16. LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID
)


# ============================================================
# 17. OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 18. TRAIN
# ============================================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    batches = 0

    for input_ids, target_ids in train_loader:

        input_ids = input_ids.to(DEVICE)
        target_ids = target_ids.to(DEVICE)

        optimizer.zero_grad()

        logits = model(input_ids)

        loss = criterion(
            logits.reshape(
                -1,
                VOCAB_SIZE
            ),
            target_ids.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        total_loss += loss.item()
        batches += 1

    return total_loss / batches


# ============================================================
# 19. VALIDATION
# ============================================================

def validate():

    model.eval()

    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for input_ids, target_ids in validation_loader:

            input_ids = input_ids.to(DEVICE)
            target_ids = target_ids.to(DEVICE)

            logits = model(input_ids)

            loss = criterion(
                logits.reshape(
                    -1,
                    VOCAB_SIZE
                ),
                target_ids.reshape(-1)
            )

            total_loss += loss.item()
            batches += 1

    return total_loss / batches


# ============================================================
# 20. TRAINING LOOP
# ============================================================

print()
print("====================================")
print("STARTING TOOL-CALL TRAINING")
print("====================================")


for epoch in range(
    1,
    NUM_EPOCHS + 1
):

    train_loss = train_one_epoch()

    validation_loss = validate()

    print(
        f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Validation Loss: {validation_loss:.4f}"
    )


# ============================================================
# 21. SAVE
# ============================================================

torch.save(
    {
        "model_state_dict":
            model.state_dict(),

        "vocab_size":
            VOCAB_SIZE,

        "embedding_dim":
            EMBEDDING_DIM,

        "max_sequence_length":
            MAX_SEQUENCE_LENGTH,

        "num_heads":
            NUM_HEADS,

        "num_blocks":
            NUM_BLOCKS,

        "hidden_dim":
            HIDDEN_DIM,

        "tool_call_protocol":
            "calculator_v1",
    },
    MODEL_FILE
)


print()
print("====================================")
print("TRAINING COMPLETE")
print("====================================")

print()
print("Model saved to:")
print(MODEL_FILE)