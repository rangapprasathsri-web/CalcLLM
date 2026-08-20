import sys
from pathlib import Path

import gradio as gr


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CALCLLM_DIR = PROJECT_ROOT / "CalcLLM"

TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
MODEL_DIR = PROJECT_ROOT / "model"


# ============================================================
# PYTHON PATH
# ============================================================

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CALCLLM_DIR))
sys.path.insert(0, str(TOKENIZER_DIR))
sys.path.insert(0, str(MODEL_DIR))


# ============================================================
# IMPORT CALCLLM
# ============================================================

from CalcLLM.inference import run_calcllm


# ============================================================
# CHAT FUNCTION
# ============================================================

def chat(message, history):

    if message is None:
        return history

    message = message.strip()

    if not message:
        return history

    try:

        result = run_calcllm(message)

        final_answer = result["tool_result"]

        # ----------------------------------------
        # Handle tool errors
        # ----------------------------------------

        if isinstance(final_answer, dict):

            answer_text = (
                "⚠️ "
                + str(final_answer)
            )

        else:

            # Convert 62.0 → 62
            if (
                isinstance(final_answer, float)
                and final_answer.is_integer()
            ):
                final_answer = int(
                    final_answer
                )

            answer_text = str(
                final_answer
            )


        # ----------------------------------------
        # Add messages
        # ----------------------------------------

        history.append(
            {
                "role": "user",
                "content": message
            }
        )

        history.append(
            {
                "role": "assistant",
                "content": answer_text
            }
        )

        return history

    except Exception as error:

        history.append(
            {
                "role": "user",
                "content": message
            }
        )

        history.append(
            {
                "role": "assistant",
                "content": (
                    "⚠️ Error: "
                    + str(error)
                )
            }
        )

        return history


# ============================================================
# CLEAR CHAT
# ============================================================

def clear_chat():

    return []


# ============================================================
# GRADIO UI
# ============================================================

with gr.Blocks(
    title="CalcLLM"
) as demo:

    gr.Markdown(
        """
# 🧮 CalcLLM

### Tool-Calling Calculator AI

Ask CalcLLM a mathematical question.

Examples:

- What is 25 plus 37?
- What is 50 minus 18?
- What is 12 multiplied by 7?
- What is 100 divided by 4?
- What is the product of 25 and 4?
"""
    )


    # --------------------------------------------------------
    # CHATBOT
    # --------------------------------------------------------

    chatbot = gr.Chatbot(
        label="CalcLLM",
        height=500
    )


    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    message = gr.Textbox(
        placeholder=(
            "Ask a calculation..."
        ),
        label="Your question",
        lines=1
    )


    # --------------------------------------------------------
    # BUTTONS
    # --------------------------------------------------------

    with gr.Row():

        send_button = gr.Button(
            "Calculate",
            variant="primary"
        )

        clear_button = gr.Button(
            "Clear"
        )


    # --------------------------------------------------------
    # SEND
    # --------------------------------------------------------

    send_button.click(
        fn=chat,
        inputs=[
            message,
            chatbot
        ],
        outputs=[
            chatbot
        ]
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=message
    )


    # --------------------------------------------------------
    # ENTER KEY
    # --------------------------------------------------------

    message.submit(
        fn=chat,
        inputs=[
            message,
            chatbot
        ],
        outputs=[
            chatbot
        ]
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=message
    )


    # --------------------------------------------------------
    # CLEAR
    # --------------------------------------------------------

    clear_button.click(
        fn=clear_chat,
        inputs=None,
        outputs=chatbot
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    print(
        "===================================="
    )

    print(
        "CALCLLM GRADIO"
    )

    print(
        "===================================="
    )

    print()

    print(
        "Starting Gradio..."
    )

    print()

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860
    )