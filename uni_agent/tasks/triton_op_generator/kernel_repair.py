"""Make a model-written Triton candidate legal enough to compile.

The 4B coding agent often emits a real ``@triton.jit`` kernel, then dies on
surface errors before the Ascend compiler runs: ``tl.constant`` annotations,
``offset=`` on ``tl.load``, host-side ``tl.cdiv``, and undefined grid names
such as ``BLOCK_N``. This pass rewrites only those blockers. It does not
replace the kernel body with a known-good implementation.
"""

from __future__ import annotations

import ast
import re

_BAD_ANNOTATION = re.compile(r":\s*tl\.(?!constexpr\b)[A-Za-z_][A-Za-z0-9_]*")
_CONSTEXPR_DEFAULT = re.compile(r"(:\s*tl\.constexpr)\s*=\s*[^,\n)]+")
_LOAD_STORE = re.compile(r"\btl\.(?:load|store)\s*\(")
_OFFSET_KW = re.compile(r",\s*offset\s*=\s*[^,)]*")


def repair_triton_candidate(source: str) -> str:
    """Return ``source`` with known Ascend Triton compile blockers removed.

    Files that are not a Triton ``ModelNew`` are returned unchanged.
    """
    if "@triton.jit" not in source or "class ModelNew" not in source:
        return source
    cleaned = _strip_illegal_surface(source)
    try:
        tree = ast.parse(cleaned)
    except SyntaxError:
        return cleaned
    replacements = _host_replacements(cleaned, tree)
    rewritten = _apply(cleaned, replacements)
    if any(text == "triton.cdiv" for _, _, text in replacements) and not _binds_triton(tree):
        rewritten = "import triton\n" + rewritten
    return rewritten


def _strip_illegal_surface(source: str) -> str:
    source = _BAD_ANNOTATION.sub("", source)
    source = _CONSTEXPR_DEFAULT.sub(r"\1", source)
    return _strip_offset_kwargs(source)


def _strip_offset_kwargs(source: str) -> str:
    parts: list[str] = []
    cursor = 0
    for match in _LOAD_STORE.finditer(source):
        parts.append(source[cursor:match.start()])
        end = _matching_paren(source, match.end() - 1)
        if end is None:
            parts.append(source[match.start():])
            return "".join(parts)
        args = _OFFSET_KW.sub("", source[match.end():end])
        parts.append(source[match.start():match.end()])
        parts.append(args)
        parts.append(")")
        cursor = end + 1
    parts.append(source[cursor:])
    return "".join(parts)


def _matching_paren(source: str, open_index: int) -> int | None:
    depth = 0
    for index in range(open_index, len(source)):
        char = source[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _host_replacements(source: str, tree: ast.AST) -> list[tuple[int, int, str]]:
    line_starts = _line_starts(source)
    jit_spans = [
        (node.lineno, node.end_lineno or node.lineno)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_triton_jit(node)
    ]
    defined_globals = _module_bindings(tree)
    replacements: list[tuple[int, int, str]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if _covers(fn.lineno, jit_spans):
            continue
        defined = defined_globals | _function_bindings(fn)
        for node in ast.walk(fn):
            if _covers(getattr(node, "lineno", 0), jit_spans):
                continue
            if _is_tl_cdiv(node):
                span = _span(line_starts, node)
                if span is not None:
                    replacements.append((*span, "triton.cdiv"))
        for expr in _grid_expressions(fn, jit_spans):
            for name in ast.walk(expr):
                if not isinstance(name, ast.Name) or not isinstance(name.ctx, ast.Load):
                    continue
                if name.id in defined:
                    continue
                span = _span(line_starts, name)
                if span is not None:
                    replacements.append((*span, "1"))
    return _drop_nested(replacements)


def _grid_expressions(fn: ast.AST, jit_spans: list[tuple[int, int]]) -> list[ast.AST]:
    found: list[ast.AST] = []
    for node in ast.walk(fn):
        if _covers(getattr(node, "lineno", 0), jit_spans):
            continue
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "grid" for target in node.targets
        ):
            found.append(node.value)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "grid"
            and node.value is not None
        ):
            found.append(node.value)
        elif isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Name):
            found.append(node.slice)
    return found


def _is_triton_jit(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(_decorator_is_jit(dec) for dec in fn.decorator_list)


def _decorator_is_jit(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr == "jit"
    return isinstance(node, ast.Name) and node.id == "jit"


def _is_tl_cdiv(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "cdiv"
        and isinstance(node.value, ast.Name)
        and node.value.id == "tl"
    )


def _module_bindings(tree: ast.AST) -> set[str]:
    names = {
        "torch", "nn", "triton", "tl", "range", "len", "int", "float",
        "min", "max", "print", "abs", "bool", "enumerate", "zip", "map",
    }
    for node in getattr(tree, "body", []):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    return names


def _binds_triton(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Import):
            continue
        for alias in node.names:
            if alias.name == "triton" and alias.asname is None:
                return True
            if alias.asname == "triton":
                return True
    return False


def _function_bindings(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names = {arg.arg for arg in fn.args.args}
    names.update(arg.arg for arg in fn.args.posonlyargs)
    names.update(arg.arg for arg in fn.args.kwonlyargs)
    if fn.args.vararg is not None:
        names.add(fn.args.vararg.arg)
    if fn.args.kwarg is not None:
        names.add(fn.args.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def _covers(lineno: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= lineno <= end for start, end in spans)


def _line_starts(source: str) -> list[int]:
    starts = [0]
    for index, char in enumerate(source):
        if char == "\n":
            starts.append(index + 1)
    return starts


def _span(line_starts: list[int], node: ast.AST) -> tuple[int, int] | None:
    lineno = getattr(node, "lineno", None)
    end_lineno = getattr(node, "end_lineno", None)
    col = getattr(node, "col_offset", None)
    end_col = getattr(node, "end_col_offset", None)
    if None in (lineno, end_lineno, col, end_col):
        return None
    return line_starts[lineno - 1] + col, line_starts[end_lineno - 1] + end_col


def _drop_nested(replacements: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    ordered = sorted(replacements, key=lambda item: (item[0], -(item[1] - item[0])))
    kept: list[tuple[int, int, str]] = []
    for start, end, text in ordered:
        if any(prev_start <= start and end <= prev_end for prev_start, prev_end, _ in kept):
            continue
        kept.append((start, end, text))
    return kept


def _apply(source: str, replacements: list[tuple[int, int, str]]) -> str:
    for start, end, text in sorted(replacements, key=lambda item: item[0], reverse=True):
        source = source[:start] + text + source[end:]
    return source
