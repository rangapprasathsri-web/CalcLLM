import sys
from pathlib import Path

import torch


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent
)

TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
MODEL_DIR = PROJECT_ROOT / "model"

MODEL_FILE = (
    MODEL_DIR /
    "calc_llm_toolcall_trained.pt"
)


# ============================================================
# PYTHON PATH
# ============================================================

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

sys.path.insert(
    0,
    str(TOKENIZER_DIR)
)

sys.path.insert(
    0,
    str(MODEL_DIR)
)


# ============================================================
# IMPORTS
# ============================================================

from tokenizer import (
    tokenize,
    load_vocabulary,
    BOS_TOKEN,
    EOS_TOKEN,
)

from calc_llm import CalcLLM

from parser import (
    parse_tool_call,
    execute_tool_call,
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# VOCABULARY
# ============================================================

token_to_id, id_to_token = (
    load_vocabulary()
)

VOCAB_SIZE = len(
    token_to_id
)

BOS_ID = token_to_id[BOS_TOKEN]
EOS_ID = token_to_id[EOS_TOKEN]
UNK_ID = token_to_id["<UNK>"]

TOOL_ID = token_to_id["tool"]
CALL_ID = token_to_id["call"]
CALCULATOR_ID = token_to_id["calculator"]

END_ID = token_to_id["end"]

PLUS_ID = token_to_id["+"]
MINUS_ID = token_to_id["-"]
MULTIPLY_ID = token_to_id["*"]
DIVIDE_ID = token_to_id["/"]


# ============================================================
# CHECK MODEL
# ============================================================

if not MODEL_FILE.exists():

    raise FileNotFoundError(
        f"Trained model not found:\n"
        f"{MODEL_FILE}"
    )


checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE
)


# ============================================================
# MODEL CONFIG
# ============================================================

EMBEDDING_DIM = checkpoint[
    "embedding_dim"
]

MAX_SEQUENCE_LENGTH = checkpoint[
    "max_sequence_length"
]

NUM_HEADS = checkpoint[
    "num_heads"
]

NUM_BLOCKS = checkpoint[
    "num_blocks"
]

HIDDEN_DIM = checkpoint[
    "hidden_dim"
]


# ============================================================
# CREATE MODEL
# ============================================================

model = CalcLLM(

    vocab_size=VOCAB_SIZE,

    embedding_dim=EMBEDDING_DIM,

    num_heads=NUM_HEADS,

    hidden_dim=HIDDEN_DIM,

    num_blocks=NUM_BLOCKS,

    max_sequence_length=MAX_SEQUENCE_LENGTH
)


# ============================================================
# LOAD WEIGHTS
# ============================================================

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

model.eval()


# ============================================================
# ENCODE QUESTION
# ============================================================

def encode_question(question):

    tokens = tokenize(
        question
    )

    ids = [BOS_ID]

    for token in tokens:

        ids.append(
            token_to_id.get(
                token,
                UNK_ID
            )
        )

    return ids


# ============================================================
# DECODE
# ============================================================

def decode_tokens(ids):

    tokens = []

    for token_id in ids:

        token = id_to_token.get(
            int(token_id),
            "<UNK>"
        )

        if token in [
            BOS_TOKEN,
            EOS_TOKEN
        ]:
            continue

        tokens.append(token)

    return tokens


# ============================================================
# PREDICT NEXT TOKEN
# ============================================================

def predict_next_token(token_ids):

    input_ids = token_ids[
        -MAX_SEQUENCE_LENGTH:
    ]

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():

        logits = model(
            input_tensor
        )

    return logits[
        0,
        -1
    ]


# ============================================================
# GENERATE TOOL CALL
# ============================================================

def generate_tool_call(question):

    token_ids = encode_question(
        question
    )

    generated = []


    # ========================================================
    # STEP 1
    #
    # Force first token = tool
    # ========================================================

    token_ids.append(
        TOOL_ID
    )

    generated.append(
        TOOL_ID
    )


    # ========================================================
    # STEP 2
    #
    # Generate remaining tool-call tokens
    # ========================================================

    for _ in range(
        MAX_SEQUENCE_LENGTH
    ):

        logits = predict_next_token(
            token_ids
        )


        # ----------------------------------------------------
        # Allowed token logic
        # ----------------------------------------------------

        if generated == [
            TOOL_ID
        ]:

            next_token_id = CALL_ID


        elif generated == [
            TOOL_ID,
            CALL_ID
        ]:

            next_token_id = CALCULATOR_ID


        else:

            next_token_id = torch.argmax(
                logits
            ).item()


        # ----------------------------------------------------
        # EOS
        # ----------------------------------------------------

        if next_token_id == EOS_ID:

            break


        token_ids.append(
            next_token_id
        )

        generated.append(
            next_token_id
        )


        # ----------------------------------------------------
        # Stop after end tool call
        # ----------------------------------------------------

        if len(generated) >= 3:

            last_tokens = decode_tokens(
                generated[-3:]
            )

            if last_tokens == [
                "end",
                "tool",
                "call"
            ]:

                break


    return generated


# ============================================================
# RUN CALCLLM
# ============================================================

def run_calcllm(question):

    generated_ids = generate_tool_call(
        question
    )

    generated_tokens = decode_tokens(
        generated_ids
    )

    generated_text = " ".join(
        generated_tokens
    )


    tool_call = parse_tool_call(
        generated_text
    )


    tool_result = execute_tool_call(
        tool_call
    )


    return {

        "generated_tokens":
            generated_tokens,

        "generated_text":
            generated_text,

        "tool_call":
            tool_call,

        "tool_result":
            tool_result
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "===================================="
    )

    print(
        "CALCLLM TOOL-CALL INFERENCE"
    )

    print(
        "===================================="
    )

    print()
    print("Device:")
    print(DEVICE)

    print()
    print("Vocabulary size:")
    print(VOCAB_SIZE)

    print()
    print("Model:")
    print(MODEL_FILE)

    print()
    print("Model loaded successfully.")


    questions = [

        "What is 999 plus 1?",
        "What is 999 multiplied by 2?",
        "What is the quotient of 999 and 3?"
    ]
    


    for question in questions:

        print()
        print(
            "===================================="
        )

        print("QUESTION")
        print(
            "===================================="
        )

        print()
        print(question)


        result = run_calcllm(
            question
        )


        print()
        print("LLM GENERATED:")
        print(
            result["generated_text"]
        )


        print()
        print("TOOL CALL:")
        print(
            result["tool_call"]
        )


        print()
        print("TOOL RESULT:")
        print(
            result["tool_result"]
        )


        print()
        print("FINAL ANSWER:")

        answer = result[
            "tool_result"
        ]

        if isinstance(answer, dict):

            print(answer)

        elif (
            isinstance(answer, float)
            and answer.is_integer()
        ):

            print(int(answer))

        else:

            print(answer)


    print()
    print(
        "===================================="
    )

    print(
        "INFERENCE COMPLETE"
    )

    print(
        "===================================="
    )