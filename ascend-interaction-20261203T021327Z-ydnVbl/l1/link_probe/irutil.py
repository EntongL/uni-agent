"""Text utilities for splitting and splicing Triton IR functions.

The linker uses this module only. It does not import component sources.
"""

from __future__ import annotations

import hashlib
import re


def stable_hash(payload: str | bytes) -> str:
    if isinstance(payload, str):
        payload = payload.encode()
    return hashlib.sha256(payload).hexdigest()


def _matching_paren(text: str, open_at: int) -> int:
    depth = 0
    for index in range(open_at, len(text)):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    raise RuntimeError("unbalanced parenthesis in TTIR location")


def strip_locations(text: str) -> str:
    pieces: list[str] = []
    cursor = 0
    while True:
        found = text.find("loc(", cursor)
        if found < 0:
            pieces.append(text[cursor:])
            break
        if found > 0 and text[found - 1] not in " \n\t":
            pieces.append(text[cursor : found + 4])
            cursor = found + 4
            continue
        end = _matching_paren(text, found + 3)
        start = found - 1 if found > 0 and text[found - 1] in " \t" else found
        pieces.append(text[cursor:start])
        cursor = end + 1
    text = "".join(pieces)
    text = re.sub(r"(?m)^#loc\d*\s*=\s*\n?", "", text)
    return text


def _matching_brace(text: str, open_at: int) -> int:
    depth = 0
    for index in range(open_at, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    raise RuntimeError("unbalanced brace in TTIR")


def signature_of(header: str) -> str:
    if '@"' in header:
        search_from = header.find('"', header.find('@"') + 2) + 1
    else:
        search_from = header.find("@")
    open_paren = header.find("(", search_from)
    if open_paren < 0:
        raise RuntimeError(f"function header has no signature: {header!r}")
    depth = 0
    end = None
    for index in range(open_paren, len(header)):
        if header[index] == "(":
            depth += 1
        elif header[index] == ")":
            depth -= 1
            if depth == 0:
                end = index
                break
    if end is None:
        raise RuntimeError("unbalanced signature")
    signature = header[open_paren : end + 1]
    rest = header[end + 1 :]
    arrow = re.search(r"->\s*(\S+)", rest)
    if arrow is not None and "attributes" not in rest[: arrow.start()]:
        signature += " -> " + arrow.group(1)
    return re.sub(r"\s+", " ", signature).strip()


def strip_unreachable_blocks(function_text: str) -> str:
    marker = function_text.find("\n  ^bb")
    if marker < 0:
        marker = function_text.find("\n^bb")
    if marker < 0:
        return function_text
    close = function_text.rfind("}")
    return function_text[:marker].rstrip() + "\n" + function_text[close:]


def extract_functions(text: str) -> list[dict[str, str]]:
    functions = []
    cursor = 0
    while True:
        start = text.find("tt.func", cursor)
        if start < 0:
            break
        if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
            cursor = start + len("tt.func")
            continue
        attr_open = text.find("{", start)
        attr_end = _matching_brace(text, attr_open)
        body_open = text.find("{", attr_end)
        body_end = _matching_brace(text, body_open)
        chunk = strip_unreachable_blocks(text[start : body_end + 1].strip())
        header = text[start:attr_open]
        name_match = re.search(r'@(?:"([^"]+)"|([A-Za-z0-9_]+))', header)
        if name_match is None:
            raise RuntimeError(f"TTIR function has no symbol: {header!r}")
        kind = "public" if "tt.func public" in header else "private"
        functions.append(
            {
                "name": name_match.group(1) or name_match.group(2),
                "kind": kind,
                "signature": signature_of(header),
                "text": chunk,
            }
        )
        cursor = body_end + 1
    if not functions:
        raise RuntimeError("TTIR module contains no tt.func")
    return functions


def retarget_symbol(function_text: str, old: str, new: str) -> str:
    needle = f"@{old}"
    if needle not in function_text:
        raise RuntimeError(f"{needle} is not in the caller")
    return function_text.replace(needle, f"@{new}")


def rename_definition(function_text: str, symbol: str) -> str:
    return re.sub(r"@[\w]+", f"@{symbol}", function_text, count=1)


def build_module(functions: list[str]) -> str:
    body = "\n".join(functions)
    return f"module {{\n{body}\n}}\n"


def signature_diagnostic(expected: str, actual: str) -> str:
    expected_types = re.findall(r"\b(?:f16|f32|bf16|i32|i64|f64)\b", expected)
    actual_types = re.findall(r"\b(?:f16|f32|bf16|i32|i64|f64)\b", actual)
    if expected_types != actual_types:
        return "E_DTYPE"
    return "E_TILE"
