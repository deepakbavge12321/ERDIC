import ast
import math
import operator
import re
from collections.abc import Callable
from typing import cast

OPERATORS: dict[type[ast.AST], Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.UAdd: operator.pos, ast.USub: operator.neg,
}


def calculate(expression: str) -> int | float:
    if len(expression) > 100:
        raise ValueError("expression is too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 45:
            raise ValueError("expression is too complex")
        return evaluate(tree.body)
    except (SyntaxError, ArithmeticError, RecursionError) as exc:
        raise ValueError("invalid arithmetic expression") from exc


def evaluate(node: ast.expr) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        result = cast(int | float, node.value)
    elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        result = OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        result = OPERATORS[type(node.op)](evaluate(node.operand))
    else:
        raise ValueError("arithmetic supports only numbers, parentheses, +, -, *, / and %")
    if not math.isfinite(result) or abs(result) > 1e15:
        raise ValueError("expression exceeds numeric limits")
    return result


def question_calculation(question: str) -> dict[str, int | float | str] | None:
    question = question.replace("×", "*").replace("÷", "/")
    for match in re.finditer(r"(?<![\w.])[-+(]*\s*\d[\d. ()+*/%\-]*", question):
        expression = match[0].strip().rstrip(".")
        if re.search(r"\d\s*\)*\s*[-+*/%]\s*\(?\s*[-+]?\d", expression):
            try:
                return {"tool": "calculator", "expression": expression, "value": calculate(expression)}
            except ValueError:
                continue
    return None
