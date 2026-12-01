"""Strict parser for explicit textual execution requests."""
import json

def _parse_tool_call_json(text: str) -> tuple | None:
    """Validate a complete, explicit execute tool-call envelope."""
    import ast

    try:
        data = json.loads(text.strip())
    except (ValueError, TypeError, AttributeError):
        return None
    if not isinstance(data, dict):
        return None
    calls = data.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        return None
    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function":
        return None
    fn = call.get("function")
    if not isinstance(fn, dict) or fn.get("name") != "execute":
        return None
    args = fn.get("arguments")
    if not isinstance(args, dict):
        return None
    code = args.get("code")
    desc = args.get("description", "Executing...")
    if not isinstance(code, str) or not code.strip() or not isinstance(desc, str):
        return None
    try:
        ast.parse(code, mode="exec")
    except (SyntaxError, ValueError, TypeError):
        return None
    return (code, desc, "tool_call_json")
