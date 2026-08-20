import random
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

NUM_EXAMPLES = 10000

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_FILE = PROJECT_ROOT / "Data" / "data.txt"

random.seed(42)


# ============================================================
# QUESTION TEMPLATES
# ============================================================

addition_templates = [

    "What is {a} plus {b}?",
    "Calculate {a} plus {b}.",
    "Add {a} and {b}.",
    "What is the sum of {a} and {b}?",
    "What is {a} added to {b}?",
    "Find the sum of {a} and {b}.",
]


subtraction_templates = [

    "What is {a} minus {b}?",
    "Calculate {a} minus {b}.",
    "Subtract {b} from {a}.",
    "What is the difference between {a} and {b}?",
    "Find the difference between {a} and {b}.",
]


multiplication_templates = [

    "What is {a} multiplied by {b}?",
    "Calculate {a} multiplied by {b}.",
    "Multiply {a} by {b}.",
    "What is {a} times {b}?",

    # NEW
    "What is the product of {a} and {b}?",
    "Calculate the product of {a} and {b}.",
    "Find the product of {a} and {b}.",
]


division_templates = [

    "What is {a} divided by {b}?",
    "Calculate {a} divided by {b}.",
    "Divide {a} by {b}.",
    "What is the quotient of {a} and {b}?",

    # NEW
    "Calculate the quotient of {a} and {b}.",
    "Find the quotient of {a} and {b}.",
]


# ============================================================
# GENERATE DATASET
# ============================================================

data = []


for _ in range(NUM_EXAMPLES):

    operation = random.choice(
        [
            "addition",
            "subtraction",
            "multiplication",
            "division",
        ]
    )


    # ========================================================
    # ADDITION
    # ========================================================

    if operation == "addition":

        a = random.randint(0, 999)
        b = random.randint(0, 999)

        answer = a + b

        template = random.choice(
            addition_templates
        )


    # ========================================================
    # SUBTRACTION
    # ========================================================

    elif operation == "subtraction":

        a = random.randint(0, 999)
        b = random.randint(0, 999)

        # Keep answer non-negative
        if b > a:
            a, b = b, a

        answer = a - b

        template = random.choice(
            subtraction_templates
        )


    # ========================================================
    # MULTIPLICATION
    # ========================================================

    elif operation == "multiplication":

        a = random.randint(0, 999)
        b = random.randint(0, 999)

        answer = a * b

        template = random.choice(
            multiplication_templates
        )


    # ========================================================
    # DIVISION
    # ========================================================

    else:

        # Avoid division by zero
        b = random.randint(1, 99)

        # Generate an exact division problem
        answer = random.randint(0, 999)

        a = b * answer

        template = random.choice(
            division_templates
        )


    # ========================================================
    # CREATE QUESTION
    # ========================================================

    question = template.format(
        a=a,
        b=b
    )


    # ========================================================
    # CREATE TOOL-CALL TRAINING EXAMPLE
    # ========================================================

    if operation == "addition":

        operator = "+"

    elif operation == "subtraction":

        operator = "-"

    elif operation == "multiplication":

        operator = "*"

    else:

        operator = "/"


    # Example:
    #
    # What is the product of 5 and 5?
    # TOOL_CALL calculator 5 * 5 END_TOOL_CALL

    line = (
        f"{question} "
        f"TOOL_CALL calculator "
        f"{a} {operator} {b} "
        f"END_TOOL_CALL"
    )

    data.append(line)


# ============================================================
# SAVE DATASET
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    for line in data:

        file.write(line + "\n")


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("====================================")
print("CALCLLM TOOL-CALL DATASET")
print("====================================")

print()

print(
    "Dataset generated successfully!"
)

print(
    f"Number of examples: {len(data)}"
)

print()

print(
    "Dataset file:"
)

print(
    OUTPUT_FILE
)

print()

print(
    "First 10 examples:"
)

for line in data[:10]:

    print(line)


# ============================================================
# CHECK NEW TRAINING PHRASES
# ============================================================

print()

print("====================================")
print("TEMPLATE CHECK")
print("====================================")

product_examples = [
    line
    for line in data
    if "product" in line.lower()
]

quotient_examples = [
    line
    for line in data
    if "quotient" in line.lower()
]

print()

print(
    f"Product examples generated: "
    f"{len(product_examples)}"
)

print(
    f"Quotient examples generated: "
    f"{len(quotient_examples)}"
)

print()

print("Example product training data:")

for line in product_examples[:3]:

    print(line)