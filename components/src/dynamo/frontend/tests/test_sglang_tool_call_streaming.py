import json
import os
import re
import pytest
from sglang.srt.entrypoints.openai.protocol import Function as SglangFunction
from sglang.srt.entrypoints.openai.protocol import Tool as SglangTool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from dynamo.frontend.sglang_prepost import SglangStreamingPostProcessor

pytestmark = [pytest.mark.unit, pytest.mark.sglang, pytest.mark.gpu_0]

TOKENIZER_DIR = os.environ.get("DYN_TEST_KIMI_K3_TOKENIZER", "")
BATCH_TOKENS = 4
MIN_FRAGMENTS_INSIDE = 2
LIST_TOOLS = [
    SglangTool(
        type="function",
        function=SglangFunction(
            name="CallMcpTool",
            description="Call a tool on an MCP server",
            parameters={
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "toolName": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["server", "toolName", "arguments"],
            },
        ),
    ),
]
CONTENTS = "line of the file body, " * 200
MAP_ARGUMENTS = {"path": "/tmp/notes.md", "contents": CONTENTS}
OUTPUT = (
    "<|open|>tools<|sep|>"
    '<|open|>call tool="CallMcpTool" index="1"<|sep|>'
    '<|open|>argument key="server" type="string"<|sep|>fs<|close|>argument<|sep|>'
    '<|open|>argument key="toolName" type="string"<|sep|>write_file<|close|>argument<|sep|>'
    '<|open|>argument key="arguments" type="object"<|sep|>'
    + json.dumps(MAP_ARGUMENTS)
    + "<|close|>argument<|sep|>"
    "<|close|>call<|sep|>"
    "<|close|>tools<|sep|>"
)


@pytest.fixture(scope="module")
def tokenizer():
    """A Kimi-K3 tokenizer from DYN_TEST_KIMI_K3_TOKENIZER; the tests skip without one."""
    if not os.path.isdir(TOKENIZER_DIR):
        pytest.skip("set DYN_TEST_KIMI_K3_TOKENIZER to a Kimi-K3 model directory")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        TOKENIZER_DIR,
        trust_remote_code=True,
    )


def run(tokenizer) -> list[dict]:
    """The choices the post-processor emits for OUTPUT fed in BATCH_TOKENS-token batches."""
    post = SglangStreamingPostProcessor(
        tokenizer=tokenizer,
        tool_call_parser=FunctionCallParser(
            tools=LIST_TOOLS,
            tool_call_parser="kimi_k3",
        ),
        reasoning_parser=None,
        tool_call_parser_name="kimi_k3",
    )
    list_token_ids = tokenizer.encode(
        OUTPUT,
        add_special_tokens=False,
    )
    list_choices = []
    for start in range(0, len(list_token_ids), BATCH_TOKENS):
        is_last = start + BATCH_TOKENS >= len(list_token_ids)
        choice = post.process_output(
            {
                "token_ids": list_token_ids[start : start + BATCH_TOKENS],
                "finish_reason": "stop" if is_last else None,
            }
        )
        if choice:
            list_choices.append(choice)
    return list_choices


def calls_of(list_choices: list[dict]) -> list[tuple[bool, dict]]:
    """(is the finishing chunk, tool_call delta) for every tool_call delta, in order."""
    return [
        (choice["finish_reason"] is not None, tool_call)
        for choice in list_choices
        for tool_call in choice["delta"].get("tool_calls") or []
    ]


def assembled(list_calls: list[tuple[bool, dict]]) -> dict:
    """The single call's arguments, joined from its deltas and parsed."""
    assert {tool_call["index"] for _, tool_call in list_calls} == {0}
    list_headers = [tool_call for _, tool_call in list_calls if "id" in tool_call]
    assert len(list_headers) == 1
    assert list_headers[0]["function"]["name"] == "CallMcpTool"
    return json.loads(
        "".join(tool_call["function"].get("arguments", "") for _, tool_call in list_calls)
    )


def test_arguments_stream_before_finish(tokenizer, monkeypatch):
    monkeypatch.setenv(SglangStreamingPostProcessor.ENV_STREAM_TOOL_CALLS, "1")
    list_choices = run(tokenizer)
    list_calls = calls_of(list_choices)
    assert assembled(list_calls) == {
        "server": "fs",
        "toolName": "write_file",
        "arguments": MAP_ARGUMENTS,
    }
    list_early = [tool_call for is_final, tool_call in list_calls if not is_final]
    assert "id" in list_early[0]
    full_arguments = "".join(tool_call["function"].get("arguments", "") for _, tool_call in list_calls)
    contents_start = full_arguments.index('"contents": "') + len('"contents": "')
    contents_end = contents_start + len(CONTENTS)
    position = 0
    list_inside = []
    for tool_call in list_early:
        fragment = tool_call["function"].get("arguments", "")
        if fragment and position < contents_end and position + len(fragment) > contents_start:
            list_inside.append(fragment)
        position += len(fragment)
    assert len(list_inside) >= MIN_FRAGMENTS_INSIDE
    assert list_choices[-1]["finish_reason"] == "tool_calls"
    assert not any(choice["delta"].get("content") for choice in list_choices)


def test_default_still_emits_the_call_whole_at_finish(tokenizer, monkeypatch):
    monkeypatch.delenv(SglangStreamingPostProcessor.ENV_STREAM_TOOL_CALLS, raising=False)
    list_choices = run(tokenizer)
    list_calls = calls_of(list_choices)
    assert len(list_calls) == 1
    assert list_calls[0][0]
    assert assembled(list_calls) == {
        "server": "fs",
        "toolName": "write_file",
        "arguments": MAP_ARGUMENTS,
    }
    assert list_choices[-1]["finish_reason"] == "tool_calls"


SHORT_TOOLS = [
    SglangTool(
        type="function",
        function=SglangFunction(
            name="get_weather",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        ),
    ),
]
SHORT_OUTPUT = (
    "I'll check.<|close|>response<|sep|>"
    "<|open|>tools<|sep|>"
    '<|open|>call tool="get_weather" index="1"<|sep|>'
    '<|open|>argument key="city" type="string"<|sep|>Paris<|close|>argument<|sep|>'
    "<|close|>call<|sep|>"
    "<|close|>tools<|sep|>"
)
LIST_BATCH_SIZES = (1, 4, 20)
MARKER_PATTERN = re.compile(r"(<\|[a-z_]+\|>)")


def encode_with_markers(tokenizer, text: str) -> list[int]:
    """Token ids of model output text, every <|...|> marker as its special token."""
    list_token_ids = []
    for piece in MARKER_PATTERN.split(text):
        if MARKER_PATTERN.fullmatch(piece):
            list_token_ids.append(tokenizer.convert_tokens_to_ids(piece))
        elif piece:
            list_token_ids.extend(tokenizer.encode(piece, add_special_tokens=False))
    return list_token_ids


@pytest.mark.parametrize("batch_tokens", LIST_BATCH_SIZES)
def test_header_and_arguments_in_one_chunk_are_sent_once(tokenizer, monkeypatch, batch_tokens):
    monkeypatch.setenv(SglangStreamingPostProcessor.ENV_STREAM_TOOL_CALLS, "1")
    post = SglangStreamingPostProcessor(
        tokenizer=tokenizer,
        tool_call_parser=FunctionCallParser(
            tools=SHORT_TOOLS,
            tool_call_parser="kimi_k3",
        ),
        reasoning_parser=None,
        tool_call_parser_name="kimi_k3",
    )
    list_token_ids = encode_with_markers(tokenizer, SHORT_OUTPUT)
    list_choices = []
    for start in range(0, len(list_token_ids), batch_tokens):
        is_last = start + batch_tokens >= len(list_token_ids)
        choice = post.process_output(
            {
                "token_ids": list_token_ids[start : start + batch_tokens],
                "finish_reason": "stop" if is_last else None,
            }
        )
        if choice:
            list_choices.append(choice)
    list_calls = calls_of(list_choices)
    list_headers = [tool_call for _, tool_call in list_calls if "id" in tool_call]
    assert len(list_headers) == 1
    assert list_headers[0]["function"]["name"] == "get_weather"
    arguments = "".join(tool_call["function"].get("arguments", "") for _, tool_call in list_calls)
    assert json.loads(arguments) == {"city": "Paris"}
