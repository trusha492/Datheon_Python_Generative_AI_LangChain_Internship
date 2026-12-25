
import ast
import operator
import math

from langchain_core.tools import tool


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
}


CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def validate_number(value):

    if type(value) not in (int, float):
        raise ValueError("Only real numbers are supported.")

    if abs(value) > 1e100:
        raise ValueError("Number is too large.")

    if not math.isfinite(value):
        raise ValueError("Result must be finite.")

    return value


def evaluate(node):

    if isinstance(node, ast.Constant):
        return validate_number(node.value)

    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]

    if isinstance(node, ast.BinOp):

        operator_type = type(node.op)

        if operator_type not in OPERATORS:
            raise ValueError("Unsupported operator.")

        left = evaluate(node.left)
        right = evaluate(node.right)

        if operator_type is ast.Pow and abs(right) > 100:
            raise ValueError("Exponent is too large.")

        result = OPERATORS[operator_type](left, right)

        return validate_number(result)

    if isinstance(node, ast.UnaryOp):

        operator_type = type(node.op)

        if operator_type in OPERATORS:
            result = OPERATORS[operator_type](
                evaluate(node.operand)
            )
            return validate_number(result)

    if isinstance(node, ast.Call):

        if (
            isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
        ):

            arguments = [
                evaluate(arg) for arg in node.args
            ]

            result = FUNCTIONS[node.func.id](*arguments)

            return validate_number(result)

    raise ValueError("Unsupported mathematical expression.")


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression.
    Supports arithmetic, percentages, powers using **,
    square roots, logarithms and trigonometric functions.
    Trigonometric functions use radians."""

    try:

        if len(expression) > 500:
            raise ValueError("Expression is too long.")

        tree = ast.parse(expression, mode="eval")

        if sum(1 for _ in ast.walk(tree)) > 100:
            raise ValueError("Expression is too complex.")

        result = evaluate(tree.body)

        return f"{expression} = {result}"

    except Exception as e:
        return f"Calculation error: {str(e)}"