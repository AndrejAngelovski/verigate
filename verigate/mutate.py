"""Small, single-point changes to a function, used to measure how much a contract pins down."""
from __future__ import annotations

import ast
import copy

MAX_MUTANTS = 40

_BINOP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.FloorDiv: ast.Mult, ast.Mod: ast.FloorDiv}
_CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In}


def _docstring_node(fn: ast.FunctionDef):
    first = fn.body[0] if fn.body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return first.value
    return None


def _options(node: ast.AST, returns: str | None):
    """Yield (apply, show_node) pairs; `apply` mutates a copy of `node` in place."""
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOP:
        yield (lambda n: setattr(n, "op", _BINOP[type(n.op)]())), True
    if isinstance(node, ast.Compare):
        for j, op in enumerate(node.ops):
            if type(op) in _CMP:
                yield (lambda n, j=j: n.ops.__setitem__(j, _CMP[type(n.ops[j])]())), True
    if isinstance(node, ast.BoolOp):
        yield (lambda n: setattr(n, "op", ast.Or() if isinstance(n.op, ast.And) else ast.And())), True
    if isinstance(node, ast.Constant) and type(node.value) is int:
        yield (lambda n: setattr(n, "value", n.value + 1)), True
        yield (lambda n: setattr(n, "value", n.value - 1)), True
    if isinstance(node, (ast.If, ast.While)):
        yield (lambda n: setattr(n, "test", ast.UnaryOp(ast.Not(), n.test))), False
    if isinstance(node, ast.Return) and node.value is not None:
        if returns == "int":
            yield (lambda n: setattr(n, "value", ast.BinOp(n.value, ast.Add(), ast.Constant(1)))), False
        elif returns == "bool":
            yield (lambda n: setattr(n, "value", ast.UnaryOp(ast.Not(), n.value))), False
        elif returns and returns.startswith("list"):
            yield (lambda n: setattr(n, "value", ast.Subscript(n.value, ast.Slice(lower=ast.Constant(1)),
                                                                ast.Load()))), False


def _show(node: ast.AST) -> str:
    if isinstance(node, (ast.If, ast.While)):
        return f"{'if' if isinstance(node, ast.If) else 'while'} {ast.unparse(node.test)}:"
    return ast.unparse(node)


def mutants(fn: ast.FunctionDef) -> list[tuple[str, ast.FunctionDef]]:
    returns = ast.unparse(fn.returns) if fn.returns is not None else None
    doc = _docstring_node(fn)
    originals = list(ast.walk(fn))
    out = []
    for i, node in enumerate(originals):
        if node is doc or node in fn.decorator_list or (fn.returns is not None and node is fn.returns):
            continue
        if any(node is a.annotation for a in fn.args.args):
            continue
        for apply, _ in _options(node, returns):
            clone = copy.deepcopy(fn)
            clone.decorator_list = []
            target = list(ast.walk(clone))[i]
            before = _show(target)
            apply(target)
            out.append((f"line {getattr(node, 'lineno', fn.lineno)}: {before}  ->  {_show(target)}", clone))
            if len(out) >= MAX_MUTANTS:
                return out
    return out
