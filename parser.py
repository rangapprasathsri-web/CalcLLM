import re

from calculator import calculate


# ============================================================
# 1. DETECT OPERATOR
# ============================================================

def detect_operator(question):

    question = question.lower()

    # --------------------------------------------------------
    # Addition
    # --------------------------------------------------------

    if (
        "plus" in question
        or "add" in question
        or "sum" in question
        or "added" in question
        or "+" in question
    ):
        return "+"


    # --------------------------------------------------------
    # Subtraction
    # --------------------------------------------------------

    if (
        "minus" in question
        or "subtract" in question
        or "difference" in question
        or "-" in question
    ):
        return "-"


    # --------------------------------------------------------
    # Multiplication
    # --------------------------------------------------------

    if (
        "multiply" in question
        or "multiplied" in question
        or "times" in question
        or "product" in question
        or "*" in question
    ):
        return "*"


    # --------------------------------------------------------
    # Division
    # --------------------------------------------------------

    if (
        "divide" in question
        or "divided" in question
        or "quotient" in question
        or "/" in question
    ):
        return "/"


    return None


# ============================================================
# 2. EXTRACT NUMBERS
# ============================================================

def extract_numbers(question):

    numbers = re.findall(
        r"\d+(?:\.\d+)?",
        question
    )

    return [
        float(number)
        for number in numbers
    ]


# ============================================================
# 3. PARSE NATURAL LANGUAGE QUESTION
# ============================================================

def parse_question(question):

    question_lower = question.lower()

    numbers = extract_numbers(
        question_lower
    )


    # --------------------------------------------------------
    # Validate numbers
    # --------------------------------------------------------

    if len(numbers) < 2:

        return {
            "error": "Could not find two numbers"
        }


    operator = detect_operator(
        question_lower
    )


    # --------------------------------------------------------
    # Validate operator
    # --------------------------------------------------------

    if operator is None:

        return {
            "error": "Could not identify operation"
        }


    # --------------------------------------------------------
    # Normal order
    #
    # Example:
    #
    # What is 25 plus 37?
    #
    # 25 + 37
    # --------------------------------------------------------

    a = numbers[0]

    b = numbers[1]


    # --------------------------------------------------------
    # Special case:
    #
    # "Subtract 127 from 583"
    #
    # Natural language means:
    #
    # 583 - 127
    #
    # NOT:
    #
    # 127 - 583
    # --------------------------------------------------------

    if (
        operator == "-"
        and "from" in question_lower
    ):

        a = numbers[1]

        b = numbers[0]


    # --------------------------------------------------------
    # Create tool call
    # --------------------------------------------------------

    return {

        "tool": "calculator",

        "arguments": {

            "a": a,

            "operator": operator,

            "b": b
        }
    }


# ============================================================
# 4. PARSE LLM TOOL CALL
# ============================================================

def parse_tool_call(text):

    if not text:

        return {
            "error": "Empty model output"
        }


    text = text.lower()


    # --------------------------------------------------------
    # Normalize special markers
    # --------------------------------------------------------

    text = text.replace(
        "<tool_call>",
        " "
    )

    text = text.replace(
        "</tool_call>",
        " "
    )

    text = text.replace(
        "tool_call",
        " "
    )


    # --------------------------------------------------------
    # Find calculator
    # --------------------------------------------------------

    if "calculator" not in text:

        return {
            "error": "Calculator tool not found"
        }


    calculator_index = text.find(
        "calculator"
    )


    calculator_text = text[
        calculator_index + len("calculator"):
    ]


    # --------------------------------------------------------
    # Remove end markers
    # --------------------------------------------------------

    calculator_text = calculator_text.replace(
        "end",
        " "
    )

    calculator_text = calculator_text.replace(
        "tool",
        " "
    )

    calculator_text = calculator_text.replace(
        "call",
        " "
    )


    # --------------------------------------------------------
    # Extract numbers
    # --------------------------------------------------------

    numbers = re.findall(
        r"\d+(?:\.\d+)?",
        calculator_text
    )


    # --------------------------------------------------------
    # Extract operators
    # --------------------------------------------------------

    operators = re.findall(
        r"[+\-*/]",
        calculator_text
    )


    if len(numbers) < 2:

        return {
            "error":
            "Could not find two numbers in tool call"
        }


    if len(operators) < 1:

        return {
            "error":
            "Could not find operator in tool call"
        }


    # --------------------------------------------------------
    # Use FIRST two numbers and FIRST operator
    #
    # This protects against malformed output such as:
    #
    # calculator 50 - 18 - 18 end tool call
    #
    # We interpret it as:
    #
    # 50 - 18
    # --------------------------------------------------------

    a = float(
        numbers[0]
    )

    b = float(
        numbers[1]
    )

    operator = operators[0]


    return {

        "tool": "calculator",

        "arguments": {

            "a": a,

            "operator": operator,

            "b": b
        }
    }


# ============================================================
# 5. EXECUTE TOOL CALL
# ============================================================

def execute_tool_call(tool_call):

    if not isinstance(
        tool_call,
        dict
    ):

        return {
            "error": "Invalid tool call"
        }


    if "error" in tool_call:

        return tool_call


    if tool_call.get("tool") != "calculator":

        return {
            "error": "Unknown tool"
        }


    arguments = tool_call.get(
        "arguments",
        {}
    )


    try:

        a = float(
            arguments["a"]
        )

        operator = arguments[
            "operator"
        ]

        b = float(
            arguments["b"]
        )

    except (
        KeyError,
        TypeError,
        ValueError
    ):

        return {
            "error":
            "Invalid calculator arguments"
        }


    try:

        return calculate(
            a,
            operator,
            b
        )

    except Exception as error:

        return {
            "error": str(error)
        }


# ============================================================
# 6. FORMAT TOOL CALL
# ============================================================

def format_tool_call(tool_call):

    if "error" in tool_call:

        return str(tool_call)


    arguments = tool_call[
        "arguments"
    ]


    return (
        "<tool_call>\n"
        f"calculator("
        f"{arguments['a']}, "
        f"{arguments['operator']}, "
        f"{arguments['b']}"
        f")\n"
        "</tool_call>"
    )


# ============================================================
# 7. TEST
# ============================================================

if __name__ == "__main__":

    print("====================================")
    print("CALCLLM TOOL-CALL PARSER TEST")
    print("====================================")


    questions = [

        "What is 25 plus 37?",

        "What is 50 minus 18?",

        "Calculate 12 multiplied by 7",

        "What is 100 divided by 4?",

        "Subtract 127 from 583",

        "What is 25 + 37?",

        "What is the product of 5 and 5?",

        "Calculate the product of 12 and 8?",

        "What is the quotient of 100 and 4?",

        "What is 15 * 6?",

        "What is 100 / 5?",

        "What is 90 - 30?",

    ]


    print()

    print(
        "NATURAL LANGUAGE TESTS"
    )

    print(
        "------------------------------------"
    )


    for question in questions:

        print()

        print(
            "Question:"
        )

        print(
            question
        )


        tool_call = parse_question(
            question
        )


        print()

        print(
            "Tool call:"
        )

        print(
            tool_call
        )


        result = execute_tool_call(
            tool_call
        )


        print()

        print(
            "Tool result:"
        )

        print(
            result
        )


    print()

    print("====================================")
    print("PARSER TEST COMPLETE")
    print("====================================")