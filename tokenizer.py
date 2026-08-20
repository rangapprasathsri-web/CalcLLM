from pathlib import Path
import re
import json


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_DIR / "Data" / "data.txt"

VOCAB_FILE = Path(__file__).parent / "vocab.json"


# ============================================================
# SPECIAL TOKENS
# ============================================================

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"


SPECIAL_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
]


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):

    return re.findall(
        r"\d+(?:\.\d+)?|[a-zA-Z]+|[+\-*/?=.]",
        text.lower()
    )


# ============================================================
# BUILD VOCABULARY
# ============================================================

def build_vocabulary():

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )


    vocabulary = set(
        SPECIAL_TOKENS
    )


    with open(
        DATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()


            if not line:

                continue


            tokens = tokenize(
                line
            )


            vocabulary.update(
                tokens
            )


    # --------------------------------------------------------
    # Sort vocabulary
    # --------------------------------------------------------

    vocabulary = sorted(
        vocabulary
    )


    # --------------------------------------------------------
    # token → ID
    # --------------------------------------------------------

    token_to_id = {

        token: index

        for index, token
        in enumerate(vocabulary)
    }


    # --------------------------------------------------------
    # ID → token
    # --------------------------------------------------------

    id_to_token = {

        index: token

        for token, index
        in token_to_id.items()
    }


    return (
        token_to_id,
        id_to_token
    )


# ============================================================
# ENCODE
# ============================================================

def encode(
    text,
    token_to_id,
    add_bos=False,
    add_eos=False
):

    tokens = tokenize(
        text
    )


    ids = []


    if add_bos:

        ids.append(
            token_to_id[BOS_TOKEN]
        )


    for token in tokens:

        token_id = token_to_id.get(
            token,
            token_to_id[UNK_TOKEN]
        )


        ids.append(
            token_id
        )


    if add_eos:

        ids.append(
            token_to_id[EOS_TOKEN]
        )


    return ids


# ============================================================
# DECODE
# ============================================================

def decode(
    ids,
    id_to_token
):

    tokens = []


    for token_id in ids:

        token = id_to_token.get(
            int(token_id),
            UNK_TOKEN
        )


        if token in SPECIAL_TOKENS:

            continue


        tokens.append(
            token
        )


    return " ".join(
        tokens
    )


# ============================================================
# SAVE VOCABULARY
# ============================================================

def save_vocabulary(
    token_to_id,
    id_to_token
):

    vocabulary_data = {

        "token_to_id":
            token_to_id,

        "id_to_token": {

            str(key): value

            for key, value
            in id_to_token.items()
        }
    }


    with open(
        VOCAB_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            vocabulary_data,
            file,
            indent=2,
            ensure_ascii=False
        )


    print()

    print(
        "Vocabulary saved to:"
    )

    print(
        VOCAB_FILE
    )


# ============================================================
# LOAD VOCABULARY
# ============================================================

def load_vocabulary():

    if not VOCAB_FILE.exists():

        raise FileNotFoundError(
            f"Vocabulary not found: {VOCAB_FILE}"
        )


    with open(
        VOCAB_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        vocabulary_data = json.load(
            file
        )


    token_to_id = (
        vocabulary_data[
            "token_to_id"
        ]
    )


    id_to_token = {

        int(key): value

        for key, value
        in vocabulary_data[
            "id_to_token"
        ].items()
    }


    return (
        token_to_id,
        id_to_token
    )


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    print(
        "===================================="
    )

    print(
        "BUILDING CALCLLM VOCABULARY"
    )

    print(
        "===================================="
    )


    token_to_id, id_to_token = (
        build_vocabulary()
    )


    print()

    print(
        "Vocabulary size:"
    )

    print(
        len(token_to_id)
    )


    # --------------------------------------------------------
    # Verify important tokens
    # --------------------------------------------------------

    required_tokens = [

        "product",
        "quotient",
        "tool",
        "call",
        "calculator",
        "end",
        "tool_call",
        "plus",
        "minus",
        "multiply",
        "divide",
    ]


    print()

    print(
        "Required token check:"
    )

    for token in required_tokens:

        if token in token_to_id:

            print(
                f"{token} -> "
                f"{token_to_id[token]}"
            )

        else:

            print(
                f"{token} -> MISSING"
            )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_vocabulary(
        token_to_id,
        id_to_token
    )


    # ========================================================
    # TOKENIZER TEST
    # ========================================================

    test_text = (
        "What is the product of 5 and 5? "
        "TOOL_CALL calculator 5 * 5 "
        "END_TOOL_CALL"
    )


    print()

    print(
        "===================================="
    )

    print(
        "TOKENIZER TEST"
    )

    print(
        "===================================="
    )


    print()

    print(
        "Original:"
    )

    print(
        test_text
    )


    tokens = tokenize(
        test_text
    )


    print()

    print(
        "Tokens:"
    )

    print(
        tokens
    )


    token_ids = encode(
        test_text,
        token_to_id,
        add_bos=True,
        add_eos=True
    )


    print()

    print(
        "Token IDs:"
    )

    print(
        token_ids
    )


    decoded = decode(
        token_ids,
        id_to_token
    )


    print()

    print(
        "Decoded:"
    )

    print(
        decoded
    )


    # ========================================================
    # LOAD TEST
    # ========================================================

    loaded_token_to_id, loaded_id_to_token = (
        load_vocabulary()
    )


    print()

    print(
        "===================================="
    )

    print(
        "VOCABULARY LOAD TEST"
    )

    print(
        "===================================="
    )


    print()

    print(
        "Loaded vocabulary size:"
    )

    print(
        len(loaded_token_to_id)
    )


    print()

    print(
        "Final verification:"
    )


    for token in [
        "product",
        "quotient",
        "calculator",
        "tool",
        "call",
        "end",
    ]:

        print(
            f"{token}: "
            f"{token in loaded_token_to_id}"
        )


    print()

    print(
        "Tokenizer test complete!"
    )