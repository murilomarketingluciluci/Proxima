import json
import unittest

from proxima_agent.agent import _extract_code, _parse_tool_call_json


class ExecutionParserTests(unittest.TestCase):
    def envelope(self, code="print(123)", name="execute"):
        return json.dumps({"tool_calls": [{"id": "call_1", "type": "function", "function": {"name": name, "arguments": {"code": code, "description": "Test"}}}]})

    def test_explicit_execution(self):
        self.assertEqual(_extract_code(self.envelope()), ("print(123)", "Test", "tool_call_json"))

    def test_explanatory_code(self):
        self.assertIsNone(_extract_code("Example:\n```python\nprint(123)\n```"))

    def test_traceback_is_not_code(self):
        self.assertIsNone(_extract_code("```python\nModuleNotFoundError: No module named 'proxima'\n```"))

    def test_invalid_syntax(self):
        self.assertIsNone(_extract_code(self.envelope("if invalid syntax")))

    def test_wrong_tool(self):
        self.assertIsNone(_extract_code(self.envelope(name="other")))

    def test_embedded_envelope(self):
        self.assertIsNone(_extract_code("Example: " + self.envelope()))

    def test_braces_inside_code(self):
        code = 'print({"key": "}"})'
        self.assertEqual(_extract_code(self.envelope(code))[0], code)

    def test_multiple_calls(self):
        obj = json.loads(self.envelope())
        obj["tool_calls"] *= 2
        self.assertIsNone(_extract_code(json.dumps(obj)))

    def test_malformed_arguments(self):
        obj = json.loads(self.envelope())
        obj["tool_calls"][0]["function"]["arguments"] = "print(123)"
        self.assertIsNone(_parse_tool_call_json(json.dumps(obj)))

    def test_non_object_json(self):
        self.assertIsNone(_extract_code("[]"))
        self.assertIsNone(_extract_code("null"))
