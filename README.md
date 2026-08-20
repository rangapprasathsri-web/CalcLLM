# 🧮 CalcLLM — A Small Arithmetic LLM with Tool Calling

CalcLLM is a small, custom-built **Transformer language model designed specifically for arithmetic reasoning and calculator tool calling**.

Instead of using a pretrained LLM, this project builds the model architecture, tokenizer, dataset, training pipeline, inference system, parser, and user interface from scratch using **PyTorch**.

The main idea behind CalcLLM is simple:

> **Let the language model understand the user's mathematical request, generate a structured calculator tool call, execute that operation, and return the result.**

For example:

```text
User:
What is 25 plus 37?

CalcLLM:
TOOL_CALL calculator 25 + 37 END_TOOL_CALL

Calculator:
62
```

The project was built as an experiment to understand how a language model can be trained to produce structured tool calls instead of directly generating the final numerical answer.

---

## 🚀 What is CalcLLM?

CalcLLM is a miniature language model specialized for arithmetic tasks.

It contains:

* A custom tokenizer
* A custom vocabulary
* Token embeddings
* Positional embeddings
* Multi-head self-attention
* Transformer blocks
* Feed-forward networks
* Layer normalization
* A language-model head
* A custom arithmetic dataset
* A PyTorch training pipeline
* Tool-call generation
* A mathematical expression parser
* A calculator execution layer
* A Gradio chat interface

The project demonstrates the basic architecture behind a modern LLM while keeping the problem small enough to understand and experiment with.

---

# 🧠 Architecture

The overall pipeline looks like this:

```text
                    User Question
                          │
                          ▼
                  ┌───────────────┐
                  │   Tokenizer   │
                  └───────┬───────┘
                          │
                          ▼
                  Token IDs / Embeddings
                          │
                          ▼
              ┌─────────────────────────┐
              │   Positional Embedding  │
              └────────────┬────────────┘
                           │
                           ▼
              ┌─────────────────────────┐
              │    Transformer Block    │
              │                         │
              │  Multi-Head Attention   │
              │           ↓             │
              │   Feed Forward Network  │
              └────────────┬────────────┘
                           │
                           ▼
                    More Transformer
                       Blocks
                           │
                           ▼
                    Layer Normalization
                           │
                           ▼
                  Language Model Head
                           │
                           ▼
                  Generated Tool Call
                           │
                           ▼
                    ┌────────────┐
                    │   Parser   │
                    └─────┬──────┘
                          │
                          ▼
                    ┌────────────┐
                    │ Calculator │
                    └─────┬──────┘
                          │
                          ▼
                       Result
```

---

# 🔢 Example

Suppose the user asks:

```text
What is 228 minus 142?
```

The model is trained to produce something similar to:

```text
TOOL_CALL calculator 228 - 142 END_TOOL_CALL
```

The parser extracts:

```text
a = 228
operator = -
b = 142
```

The calculator executes:

```python
228 - 142
```

and produces:

```text
86
```

This separates **language understanding** from **arithmetic execution**.

---

# 🏗️ Model Architecture

The current CalcLLM model uses a relatively small Transformer configuration:

| Component               | Configuration |
| ----------------------- | ------------: |
| Embedding Dimension     |            64 |
| Attention Heads         |             4 |
| Transformer Blocks      |             3 |
| Hidden Dimension        |           256 |
| Maximum Sequence Length |            32 |
| Framework               |       PyTorch |

The model is intentionally small.

The goal of this project is not to compete with large language models. The goal is to understand the fundamental components involved in building one.

---

# 🔬 Transformer Components

## Token Embedding

Each token is converted into a dense vector representation.

```text
Token
  ↓
Token ID
  ↓
Embedding Vector
```

CalcLLM uses an embedding dimension of `64`.

---

## Positional Embedding

Transformers do not inherently understand token order.

Therefore, positional information is added to the token embeddings.

For example:

```text
25 + 37
```

and

```text
37 + 25
```

contain the same tokens but have different meanings depending on the operation.

Positional embeddings help the model distinguish token positions.

---

## Multi-Head Self-Attention

CalcLLM uses multiple attention heads to allow the model to examine relationships between tokens.

For an input such as:

```text
What is 25 multiplied by 4?
```

the attention mechanism can learn relationships between:

```text
25
multiplied
4
```

and the surrounding language.

The model currently uses:

```text
4 attention heads
```

---

## Feed-Forward Network

Each Transformer block contains a feed-forward network that processes the representations produced by attention.

The hidden dimension is:

```text
256
```

while the model embedding dimension is:

```text
64
```

---

## Transformer Blocks

CalcLLM contains:

```text
3 Transformer Blocks
```

Each block combines the attention and feed-forward components to progressively transform the input representation.

---

## Language Model Head

After the Transformer blocks, the final representation is passed through a language-model head.

The head produces logits over the vocabulary.

Conceptually:

```text
Hidden Representation
        ↓
Language Model Head
        ↓
Vocabulary Probabilities
        ↓
Next Token
```

This allows the model to generate the structured tool call token by token.

---

# 🗂️ Project Structure

```text
CalcLLM/
│
├── app.py
│
├── calculator.py
├── parser.py
│
├── Data/
│   ├── data.txt
│   └── generate_dataset.py
│
├── model/
│   ├── calc_llm.py
│   ├── embedding.py
│   ├── feed_forward.py
│   ├── language_model_head.py
│   ├── multi_head_attention.py
│   ├── positional_embedding.py
│   ├── self_attention.py
│   ├── transformer_block.py
│   │
│   ├── calc_llm_trained.pt
│   └── calc_llm_toolcall_trained.pt
│
├── tokenizer/
│   ├── tokenizer.py
│   └── vocab.json
│
├── CalcLLM/
│   └── inference.py
│
└── training/
    └── train.py
```

---

# 📚 Dataset

The dataset is specifically designed for arithmetic tool calling.

Examples include:

```text
What is 228 minus 142?
TOOL_CALL calculator 228 - 142 END_TOOL_CALL
```

```text
What is 604 plus 432?
TOOL_CALL calculator 604 + 432 END_TOOL_CALL
```

```text
What is 828 multiplied by 890?
TOOL_CALL calculator 828 * 890 END_TOOL_CALL
```

```text
Calculate the quotient of 13311 and 29.
TOOL_CALL calculator 13311 / 29 END_TOOL_CALL
```

The dataset contains different natural-language variations of arithmetic questions.

This is important because the model is not simply learning one fixed sentence pattern.

For example:

```text
Add 25 and 759.
```

and:

```text
What is the sum of 25 and 759?
```

should lead to the same underlying operation.

---

# 🔤 Tokenizer

CalcLLM uses a custom tokenizer rather than relying on a pretrained tokenizer.

The tokenizer handles:

* Vocabulary creation
* Token-to-ID conversion
* ID-to-token conversion
* Special tokens
* Encoding
* Decoding
* Vocabulary persistence

The project uses special tokens including:

```text
<PAD>
<UNK>
<BOS>
<EOS>
```

The vocabulary is stored in:

```text
tokenizer/vocab.json
```

---

# 🏋️ Training

The training pipeline is implemented in:

```text
training/train.py
```

The current configuration includes:

```text
Epochs:           15
Batch Size:       32
Learning Rate:    3e-4
Sequence Length:  32
Embedding Size:   64
Attention Heads:  4
Transformer Blocks: 3
Hidden Dimension: 256
```

The project automatically selects the available device:

```python
torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

Therefore, CUDA is used when a compatible GPU is available; otherwise, training runs on the CPU.

---

# 📊 Training / Validation Split

The dataset is shuffled using a fixed random seed:

```text
42
```

The current split is:

```text
90% → Training
10% → Validation
```

This allows the model to be evaluated on examples that were not used during training.

---

# 🛠️ Tool Calling

One of the most important parts of this project is the tool-calling architecture.

Instead of asking the language model to perform arithmetic internally, CalcLLM generates a structured command.

For example:

```text
TOOL_CALL calculator 100 / 4 END_TOOL_CALL
```

The parser then extracts the operation.

The calculator supports:

```text
+
-
*
/
```

So:

```text
TOOL_CALL calculator 10 + 20 END_TOOL_CALL
```

becomes:

```text
30
```

while:

```text
TOOL_CALL calculator 100 / 4 END_TOOL_CALL
```

becomes:

```text
25
```

Division by zero is also handled explicitly.

---

# 🧩 Why Tool Calling?

Arithmetic is a useful example of a broader LLM design pattern.

A language model is good at:

```text
Understanding language
```

while a deterministic program is good at:

```text
Executing exact calculations
```

Instead of forcing the model to do both jobs, CalcLLM separates them:

```text
Natural Language
       ↓
LLM
       ↓
Structured Tool Call
       ↓
Calculator
       ↓
Exact Result
```

This is conceptually similar to how modern AI agents use external tools.

---

# 🔎 Inference Pipeline

Inference is implemented in:

```text
CalcLLM/inference.py
```

The process is approximately:

```text
User Question
      ↓
Tokenization
      ↓
Token IDs
      ↓
Transformer
      ↓
Next-token prediction
      ↓
Tool-call generation
      ↓
Tool-call parser
      ↓
Calculator
      ↓
Final result
```

The inference system also applies constrained generation logic to ensure that the generated tool call follows the expected structure.

For example, the beginning of a tool call is forced toward:

```text
tool
call
calculator
```

before generating the arithmetic expression.

---

# 🖥️ Gradio Interface

CalcLLM includes a simple web interface built with **Gradio**.

The interface allows users to enter natural-language arithmetic questions.

Example:

```text
What is 25 plus 37?
```

The application returns:

```text
62
```

Other examples:

```text
What is 50 minus 18?
```

```text
What is 12 multiplied by 7?
```

```text
What is 100 divided by 4?
```

---

# ▶️ Running the Project

## 1. Clone the repository

```bash
git clone <your-repository-url>
cd CalcLLM
```

---

## 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 3. Install dependencies

Install the required packages:

```bash
pip install torch gradio
```

If additional packages are added later, install them using:

```bash
pip install -r requirements.txt
```

---

# 🧪 Generate the Dataset

The dataset generator is located at:

```text
Data/generate_dataset.py
```

Run:

```bash
python Data/generate_dataset.py
```

This generates arithmetic training examples that follow the tool-call format.

---

# 🏋️ Train CalcLLM

Run:

```bash
python training/train.py
```

The training script:

1. Loads the vocabulary
2. Loads the dataset
3. Splits the dataset
4. Tokenizes the examples
5. Converts tokens into IDs
6. Creates training batches
7. Builds the Transformer
8. Performs forward propagation
9. Calculates the loss
10. Performs backpropagation
11. Updates model parameters
12. Evaluates on validation data
13. Saves the trained checkpoint

---

# 💾 Trained Models

The project currently contains trained checkpoints:

```text
model/calc_llm_trained.pt
```

and:

```text
model/calc_llm_toolcall_trained.pt
```

The tool-call checkpoint is used by the current inference pipeline.

---

# 🚀 Run the Gradio App

From the project root:

```bash
python app.py
```

Gradio will start the local web application.

Open the local URL shown in the terminal.

You can then ask questions such as:

```text
What is 25 plus 37?
```

```text
Calculate 100 divided by 4.
```

```text
What is 15 multiplied by 8?
```

---

# 🧪 Example Interaction

### Input

```text
What is 604 plus 432?
```

### Model-generated tool call

```text
TOOL_CALL calculator 604 + 432 END_TOOL_CALL
```

### Calculator

```text
1036
```

### Final response

```text
1036
```

---

# 🎯 What I Learned From Building This

This project was built primarily as a learning exercise, and it helped demonstrate several important concepts behind modern language models.

### 1. Transformers are not magic

A Transformer is ultimately a collection of understandable components:

```text
Embeddings
+
Position information
+
Attention
+
Feed Forward Networks
+
Normalization
+
Output projection
```

Understanding each component makes the overall architecture much easier to reason about.

---

### 2. Tokenization matters

The model doesn't directly understand:

```text
"What is 25 plus 37?"
```

It receives numerical token IDs.

Therefore:

```text
Text
 ↓
Tokens
 ↓
Token IDs
 ↓
Embeddings
```

is a fundamental part of the language-model pipeline.

---

### 3. Dataset design influences model behavior

A model can only learn the patterns represented in its training data.

For CalcLLM, the dataset teaches the relationship between:

```text
Natural-language arithmetic
```

and:

```text
Structured calculator calls
```

---

### 4. Tool calling is powerful

The model doesn't need to perform every task itself.

It can instead learn:

```text
Understand → Call Tool → Receive Result
```

This is one of the core ideas behind more advanced AI agents.

---

### 5. Small models are useful for learning

CalcLLM is intentionally tiny compared with production LLMs.

That makes it easier to inspect:

* Model architecture
* Parameters
* Training loop
* Tokenization
* Inference
* Attention
* Tool calling
* Error handling

The project therefore acts as a practical bridge between **learning Transformer theory** and **building an actual language model**.

---

# 🔮 Future Improvements

There are several directions in which CalcLLM could be extended.

### Model improvements

* Increase embedding dimension
* Increase the number of Transformer blocks
* Add better attention masking
* Experiment with different positional encoding methods
* Improve sampling strategies
* Add temperature/top-k/top-p generation

### Dataset improvements

* Generate significantly more arithmetic examples
* Add decimal calculations
* Add negative numbers
* Add larger numbers
* Add multi-step arithmetic
* Add parentheses
* Add more natural-language variations
* Add difficult edge cases

### Tool-calling improvements

* Support multiple tools
* Add a general tool registry
* Add structured JSON tool calls
* Add tool-call validation
* Add multiple-step tool execution

For example:

```text
User
 ↓
LLM
 ↓
Tool A
 ↓
Tool result
 ↓
LLM
 ↓
Tool B
 ↓
Final answer
```

### Interface improvements

* Display the generated tool call
* Display the calculation steps
* Add conversation memory
* Add model metrics
* Add token-generation visualization
* Add a model configuration panel

---

# ⚠️ Limitations

CalcLLM is a small experimental language model and should not be considered a general-purpose LLM.

Important limitations include:

* Small model size
* Limited training data
* Arithmetic-focused vocabulary
* Limited context length
* Limited natural-language coverage
* No large-scale pretraining
* No reinforcement learning
* No instruction tuning
* No production-grade safety layer

Its primary purpose is **education, experimentation, and understanding the fundamentals of LLMs**.

---

# 🧰 Technology Stack

| Technology               | Purpose                               |
| ------------------------ | ------------------------------------- |
| Python                   | Main programming language             |
| PyTorch                  | Neural network and training framework |
| Gradio                   | Web interface                         |
| JSON                     | Vocabulary storage                    |
| Transformer Architecture | Language modeling                     |
| Custom Tokenizer         | Text → token conversion               |

---

# 📌 Project Goals

The main goals of CalcLLM are:

* Understand how Transformers work internally
* Build a language model without using a pretrained LLM
* Understand tokenization
* Implement attention mechanisms
* Train a model using PyTorch
* Build a custom arithmetic dataset
* Experiment with structured generation
* Implement tool calling
* Connect an LLM with deterministic software
* Build a usable interface around the model

---

# 📜 Project Status

**Status: Working prototype / educational project**

The current implementation can:

```text
Natural-language arithmetic
          ↓
CalcLLM
          ↓
Tool Call
          ↓
Calculator
          ↓
Answer
```

The project is still open to improvements in model quality, dataset diversity, generation reliability, and tool orchestration.

---

# 🤝 Contributing

Contributions and experiments are welcome.

Possible areas for contribution include:

* Better dataset generation
* Improved tokenizer
* Transformer optimizations
* Better inference strategies
* Additional mathematical tools
* UI improvements
* Evaluation benchmarks
* Documentation

---

# ⭐ If You Find This Project Useful

If this project helps you understand how language models and tool calling work, consider giving the repository a ⭐.

The project is intentionally small so that the entire pipeline can be explored rather than hiding everything behind a pretrained API.

---

## 👨‍💻 Author

**Srirangapprasath I**

Built as a hands-on exploration of:

```text
Python
PyTorch
Transformers
LLMs
Tokenization
Attention
Model Training
Tool Calling
AI Systems
```

---

## 📄 License

Add the license of your choice before publishing the repository.

For example:

```text
MIT License
```

if you decide to release the project under the MIT License.
