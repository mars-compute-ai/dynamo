import json
from pathlib import Path
from typing import Any
import pytest
from dynamo.llm.exceptions import InvalidArgument
from dynamo.frontend.sglang_kimi_k3 import KimiK3Request
from dynamo.frontend.sglang_kimi_k3_schema import ToolSchema

pytestmark = [pytest.mark.unit, pytest.mark.sglang, pytest.mark.gpu_0]

FIXTURE_PATH = Path(__file__).parent / "data" / "kimi_k3_kvv_schema_cases.jsonl"
LIST_CASES = [json.loads(line) for line in FIXTURE_PATH.read_text().splitlines() if line.strip()]
MULTI_TYPE_CASE = "multi_type_items"
HUGE = {"maxLength": 5000000, "type": "string"}


def normalized(value: Any) -> str:
    """A JSON value in a form equal values share."""
    return json.dumps(value, sort_keys=True)


def expected_canonical(case: dict[str, Any]) -> Any:
    """walle's canonical form, except that a multi-member type union is kept, not dropped to {}."""
    want = json.loads(json.dumps(case["canonical"]))
    if case["id"] == MULTI_TYPE_CASE:
        want["properties"]["files"]["items"]["properties"]["line_ranges"] = case["schema"][
            "properties"
        ]["files"]["items"]["properties"]["line_ranges"]
    return want


def tool(parameters: dict, name: str = "t") -> dict:
    """A chat function tool with the given parameters."""
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


@pytest.mark.parametrize("case", LIST_CASES, ids=[case["id"] for case in LIST_CASES])
def test_walle_go_case(case: dict[str, Any]) -> None:
    schema = ToolSchema(case["schema"])
    if case["accepted"]:
        assert schema.is_finite()
        assert normalized(schema.canonical()) == normalized(expected_canonical(case))
    else:
        assert not schema.is_finite()


def test_type_unions_kept_kvv_enforcer_22_41() -> None:
    enforcer_22 = {
        "additionalProperties": False,
        "properties": {"xxx": {"enum": [True], "type": ["boolean", "null"]}},
        "required": ["xxx"],
        "type": "object",
    }
    enforcer_41 = {"type": ["string", "number"]}
    for inner in (enforcer_22, enforcer_41):
        wrapped = {
            "type": "object",
            "required": ["value"],
            "additionalProperties": False,
            "properties": {"value": inner},
        }
        for schema in (inner, wrapped):
            assert ToolSchema(schema).canonical() == schema
            assert ToolSchema(schema).is_finite()
    assert ToolSchema({"type": ["string", "null"], "enum": ["a", 1, None]}).canonical() == {
        "type": ["string", "null"],
        "enum": ["a", None],
    }


def test_canonical_leaves_the_schema_as_sent() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "string", "format": "date"}}}
    sent = json.loads(json.dumps(schema))
    ToolSchema(schema).canonical()
    assert schema == sent


def test_request_with_schema_without_finite_value_is_refused() -> None:
    refused = next(case for case in LIST_CASES if not case["accepted"])
    request = {"messages": [], "tools": [tool(refused["schema"])]}
    with pytest.raises(InvalidArgument, match=r"tools\[0\]\.function\.parameters"):
        KimiK3Request.canonicalize_schemas(request)


def test_request_schemas_are_canonicalized() -> None:
    impossible = {"type": "integer", "minimum": 10, "maximum": 2}
    unique_list = {"type": "array", "items": {"type": "string"}, "uniqueItems": True}
    request = {
        "messages": [
            {
                "role": "system",
                "content": "",
                "tools": [tool({"type": "object", "properties": {"b": impossible}}, "s")],
            },
        ],
        "tools": [tool({"type": "object", "properties": {"a": impossible}})],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "x",
                "schema": {"type": "object", "properties": {"l": unique_list}},
            },
        },
    }
    KimiK3Request.canonicalize_schemas(request)
    assert request["tools"][0]["function"]["parameters"]["properties"]["a"] == {}
    assert request["messages"][0]["tools"][0]["function"]["parameters"]["properties"]["b"] == {}
    assert "uniqueItems" not in json.dumps(request["response_format"])


def test_unreachable_bounds_are_dropped_issue_3() -> None:
    request = {
        "messages": [],
        "max_tokens": 300,
        "tools": [
            tool(
                {
                    "type": "object",
                    "required": ["value"],
                    "properties": {
                        "value": dict(HUGE),
                        "v": {"type": "string", "maxLength": 50},
                        "a": {"type": "array", "maxItems": 76800},
                    },
                }
            )
        ],
    }
    KimiK3Request.canonicalize_schemas(request)
    properties = request["tools"][0]["function"]["parameters"]["properties"]
    assert "maxLength" not in properties["value"]
    assert properties["v"]["maxLength"] == 50
    assert properties["a"]["maxItems"] == 76800
    assert not ToolSchema.drop_unreachable_bounds(dict(HUGE), None)


def test_grammar_schema_matches_patterns_anywhere() -> None:
    schema = {
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "pattern": "\\S"},
            "code": {"type": "string", "pattern": "^[A-Z]+$"},
            "prefix": {"type": "string", "pattern": "^ab"},
            "pattern": {"type": "string", "description": "a property named pattern"},
            "list": {"type": "array", "items": {"type": "string", "pattern": "x$"}},
        },
    }
    grammar = ToolSchema.grammar_schema(schema)
    map_properties = grammar["properties"]
    assert map_properties["keyword"]["pattern"] == ".*(?:\\S).*"
    assert map_properties["code"]["pattern"] == "^[A-Z]+$"
    assert map_properties["prefix"]["pattern"] == "(?:ab).*"
    assert map_properties["pattern"] == {"type": "string", "description": "a property named pattern"}
    assert map_properties["list"]["items"]["pattern"] == ".*(?:x)"
    assert schema["properties"]["keyword"]["pattern"] == "\\S"


def test_grammar_schema_drops_lookarounds() -> None:
    schema = {"type": "object", "properties": {"fact": {"type": "string", "pattern": "(?<=a)b"}}}
    assert ToolSchema.grammar_schema(schema)["properties"]["fact"] == {"type": "string"}
