"""Shared helpers and constants for TypeScript smell detectors."""

from __future__ import annotations

import re

from .helpers import (
    _code_text,
    _strip_ts_comments,
    _track_brace_body,
)

_MONSTER_FUNCTION_LOC = 150
_HIGH_CYCLOMATIC_THRESHOLD = 15
_NESTED_CLOSURE_THRESHOLD = 3
_CATCH_DEFAULT_FIELD_THRESHOLD = 2
_SWITCH_CASE_MINIMUM = 2

_MAX_CATCH_BODY = 1000
_MAX_SWITCH_BODY_SCAN = 5000

_ERROR_HANDLER_BASENAMES = ("logger", "errorpresentation", "errorhandler", "errorreporting")
_PRECEDING_SKIP_PATTERNS = re.compile(
    r"componentDidCatch|import\.meta\.env\.DEV|process\.env\.NODE_ENV"
)
_HANDLED_RE = re.compile(
    r"\b(?:throw|return)\b|toast\(|normalizeAndPresentError\(|presentError\(|rethrow"
)

_FUNC_RE = re.compile(r"\bfunction\s*[\w(]")
_ARROW_RE = re.compile(r"=>\s*\{")

_TS_BRANCH_PATTERNS = (
    re.compile(r"\bif\s*\("),
    re.compile(r"\belse\s+if\s*\("),
    re.compile(r"\bcase\s+"),
    re.compile(r"\bcatch\s*\("),
    re.compile(r"\bfor\s*\("),
    re.compile(r"\bwhile\s*\("),
)

_OPERATOR_BRANCH_RE = re.compile(r"&&|\|\||\?(?!=)")

_IF_START = re.compile(r"(?:else\s+)?if\s*\(")
_SINGLE_EMPTY_IF = re.compile(r"(?:else\s+)?if\s*\([^)]*\)\s*\{\s*\}\s*$")
_SINGLE_EMPTY_ELSE_IF = re.compile(r"else\s+if\s*\([^)]*\)\s*\{\s*\}\s*$")
_SINGLE_EMPTY_ELSE = re.compile(r"(?:\}\s*)?else\s*\{\s*\}\s*$")
_MULTI_IF_OPEN = re.compile(r"(?:else\s+)?if\s*\([^)]*\)\s*\{\s*$")
_MULTI_ELSE_IF_OPEN = re.compile(r"\}\s*else\s+if\s*\([^)]*\)\s*\{\s*$")
_MULTI_ELSE_OPEN = re.compile(r"\}\s*else\s*\{\s*$")
_ELSE_CONT = re.compile(r"else\s")


def _emit(
    smell_counts: dict[str, list[dict]],
    key: str,
    ctx,
    line: int,
    content: str,
) -> None:
    """Append a smell issue."""
    smell_counts[key].append({"file": ctx.filepath, "line": line, "content": content})


def _find_function_start(line: str, next_lines: list[str]) -> str | None:
    """Return function name for declarations/assignments, else None."""
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith(("interface ", "type ", "enum ", "class ")):
        return None

    declaration_match = re.match(
        r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\(",
        stripped,
    )
    if declaration_match:
        return declaration_match.group(1)

    assignment_match = re.match(
        r"^(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\b",
        stripped,
    )
    if not assignment_match:
        return None

    combined = "\n".join([stripped] + [next_line.strip() for next_line in next_lines[:2]])
    eq_pos = combined.find("=", assignment_match.end())
    if eq_pos == -1:
        return None
    after_eq = combined[eq_pos + 1 :].lstrip()
    if re.match(r"(?:async\s+)?\([^)]*\)\s*=>", after_eq):
        return assignment_match.group(1)
    if re.match(r"function\b", after_eq):
        return assignment_match.group(1)
    return None


def _find_opening_brace(lines: list[str], start: int, *, window: int = 5) -> tuple[int, int] | None:
    text = "\n".join(lines[start : min(start + window, len(lines))])
    opening_paren = text.find("(")
    if opening_paren == -1:
        for idx in range(start, min(start + window, len(lines))):
            col = lines[idx].find("{")
            if col != -1:
                return idx, col
        return None

    depth = 0
    closing_paren = -1
    for pos in range(opening_paren, len(text)):
        if text[pos] == "(":
            depth += 1
        elif text[pos] == ")":
            depth -= 1
            if depth == 0:
                closing_paren = pos
                break
    if closing_paren == -1:
        return None

    pos = closing_paren + 1
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if text[pos : pos + 2] == "=>":
        pos += 2
    elif pos < len(text) and text[pos] == ":":
        pos += 1
        nesting = {"{": 0, "<": 0, "[": 0, "(": 0}
        closing = {"}": "{", ">": "<", "]": "[", ")": "("}
        type_started = False
        while pos < len(text):
            char = text[pos]
            if not any(nesting.values()) and type_started:
                if char == "{" and text[:pos].rstrip()[-1:] not in ("|", "&"):
                    break
                if text[pos : pos + 2] == "=>":
                    pos += 2
                    break
            if not char.isspace():
                type_started = True
            if char in nesting:
                nesting[char] += 1
            elif char in closing:
                opener = closing[char]
                nesting[opener] = max(0, nesting[opener] - 1)
            elif not any(nesting.values()):
                if char == "{":
                    break
                if text[pos : pos + 2] == "=>":
                    pos += 2
                    break
            pos += 1

    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text) or text[pos] != "{":
        return None
    before = text[:pos]
    return start + before.count("\n"), len(before.rsplit("\n", 1)[-1])


def _find_opening_brace_line(lines: list[str], start: int, *, window: int = 5) -> int | None:
    location = _find_opening_brace(lines, start, window=window)
    return location[0] if location is not None else None


def _extract_function_body(
    lines: list[str], start_line: int, *, max_scan: int = 2000,
) -> str | None:
    """Extract the inner body text of a function starting at start_line."""
    location = _find_opening_brace(lines, start_line, window=5)
    if location is None:
        return None
    brace_line, brace_col = location
    scan_lines = [lines[brace_line][brace_col:]] + lines[brace_line + 1 :]
    end_line = _track_brace_body(scan_lines, 0, max_scan=max_scan)
    if end_line is None:
        return None
    body_text = "\n".join(scan_lines[: end_line + 1])
    last_brace = body_text.rfind("}")
    if last_brace == -1:
        return None
    return body_text[1:last_brace]


def _count_pattern_in_body(body: str, pattern: re.Pattern[str]) -> int:
    """Count regex matches in body that are not inside string literals."""
    return len(pattern.findall(_code_text(body)))


def _compute_ts_cyclomatic_complexity(body: str) -> int:
    """Compute cyclomatic complexity for a TypeScript function body string."""
    stripped = _strip_ts_comments(body)
    complexity = 1
    for pattern in _TS_BRANCH_PATTERNS:
        complexity += len(pattern.findall(stripped))
    complexity += len(_OPERATOR_BRANCH_RE.findall(stripped))
    return complexity


__all__ = [
    "_ARROW_RE",
    "_CATCH_DEFAULT_FIELD_THRESHOLD",
    "_ELSE_CONT",
    "_ERROR_HANDLER_BASENAMES",
    "_FUNC_RE",
    "_HANDLED_RE",
    "_HIGH_CYCLOMATIC_THRESHOLD",
    "_IF_START",
    "_MAX_CATCH_BODY",
    "_MAX_SWITCH_BODY_SCAN",
    "_MONSTER_FUNCTION_LOC",
    "_MULTI_ELSE_IF_OPEN",
    "_MULTI_ELSE_OPEN",
    "_MULTI_IF_OPEN",
    "_NESTED_CLOSURE_THRESHOLD",
    "_PRECEDING_SKIP_PATTERNS",
    "_SINGLE_EMPTY_ELSE",
    "_SINGLE_EMPTY_ELSE_IF",
    "_SINGLE_EMPTY_IF",
    "_SWITCH_CASE_MINIMUM",
    "_count_pattern_in_body",
    "_compute_ts_cyclomatic_complexity",
    "_emit",
    "_extract_function_body",
    "_find_function_start",
    "_find_opening_brace_line",
]
