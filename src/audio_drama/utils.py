from __future__ import annotations

import json
import re
from typing import Any, Optional


def extract_json_object(text: str) -> Optional[str]:
    if not text:
        return None
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", t, re.IGNORECASE)
    if m:
        t = m.group(1).strip()
    try:
        json.loads(t)
        return t
    except json.JSONDecodeError:
        pass
    depth = 0
    start = -1
    for i, ch in enumerate(t):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                chunk = t[start : i + 1]
                try:
                    json.loads(chunk)
                    return chunk
                except json.JSONDecodeError:
                    continue
    # Fallback: try to fix common issues (unescaped quotes in Chinese text)
    try:
        fixed = _fix_unescaped_quotes(t)
        if fixed != t:
            try:
                json.loads(fixed)
                return fixed
            except json.JSONDecodeError:
                pass
    except Exception:
        pass
    return None


def _fix_unescaped_quotes(text: str) -> str:
    """Heuristically escape unescaped double-quotes inside JSON string values."""
    result = []
    i = 0
    in_string = False
    escape_next = False
    while i < len(text):
        ch = text[i]
        if escape_next:
            result.append(ch)
            escape_next = False
            i += 1
            continue
        if ch == '\\':
            result.append(ch)
            escape_next = True
            i += 1
            continue
        if ch == '"' and not in_string:
            in_string = True
            result.append(ch)
            i += 1
            continue
        if ch == '"' and in_string:
            rest = text[i+1:]
            stripped = rest.lstrip()
            if stripped and stripped[0] in ':,\']}':
                in_string = False
                result.append(ch)
            else:
                result.append('\\"')
            i += 1
            continue
        result.append(ch)
        i += 1
    return ''.join(result)
