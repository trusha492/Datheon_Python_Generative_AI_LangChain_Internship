
import ast
import math
import operator


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv
}

FUNCTIONS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "abs": abs
}


def validate(value):

    if type(value) not in (int, float):
        raise ValueError("Only real numbers are allowed.")

    if abs(value) > 1e100 or not math.isfinite(value):
        raise ValueError("Number out of range.")

    return value


def calculate_node(node):

    if isinstance(node, ast.Constant):
        return validate(node.value)

    if isinstance(node, ast.BinOp):

        op = type(node.op)

        if op not in OPERATORS:
            raise ValueError("Unsupported operator.")

        left = calculate_node(node.left)
        right = calculate_node(node.right)

        if op is ast.Pow and abs(right) > 100:
            raise ValueError("Exponent too large.")

        return validate(
            OPERATORS[op](left, right)
        )

    if isinstance(node, ast.UnaryOp):

        value = calculate_node(node.operand)

        if isinstance(node.op, ast.USub):
            return validate(-value)

        if isinstance(node.op, ast.UAdd):
            return value

    if isinstance(node, ast.Call):

        if (
            isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
            and len(node.args) == 1
        ):

            value = calculate_node(node.args[0])

            return validate(
                FUNCTIONS[node.func.id](value)
            )

    raise ValueError("Unsupported expression.")


def evaluate_expression(expression):

    if len(expression) > 500:
        raise ValueError("Expression too long.")

    tree = ast.parse(expression, mode="eval")

    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("Expression too complex.")

    return calculate_node(tree.body)