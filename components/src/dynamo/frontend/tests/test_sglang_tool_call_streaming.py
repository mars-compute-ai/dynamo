# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DYN_SGLANG_STREAM_TOOL_CALLS: Kimi-K3 tool-call arguments stream as the model writes them.

Uses a local Kimi-K3 tokenizer (DYN_TEST_KIMI_K3_TOKENIZER, a model directory); skipped without one.
"""

import json
import os

import pytest
from sglang.srt.entrypoints.openai.protocol import Function as SglangFunction
from sglang.srt.entrypoints.openai.protocol import Tool as SglangTool
from sglang.srt.function_call.function_call_parser import FunctionCallParser

from dynamo.frontend.sglang_prepost import (
    STREAM_TOOL_CALLS_ENV,
    SglangStreamingPostProcessor,
)

pytestmark = [pytest.mark.unit, pytest.mark.sglang, pytest.mark.gpu_0]

TOKENIZER_DIR = os.environ.get("DYN_TEST_KIMI_K3_TOKENIZER", "")

TOOLS = [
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
    )
]
CONTENTS = "line of the file body, " * 200
ARGUMENTS = {"path": "/tmp/notes.md", "contents": CONTENTS}
OUTPUT = (
    "<|open|>tools<|sep|>"
    '<|open|>call tool="CallMcpTool" index="1"<|sep|>'
    '<|open|>argument key="server" type="string"<|sep|>fs<|close|>argument<|sep|>'
    '<|open|>argument key="toolName" type="string"<|sep|>write_file<|close|>argument<|sep|>'
    '<|open|>argument key="arguments" type="object"<|sep|>'
    + json.dumps(ARGUMENTS)
    + "<|close|>argument<|sep|>"
    "<|close|>call<|sep|>"
    "<|close|>tools<|sep|>"
)


@pytest.fixture(scope="module")
def tokenizer():
    if not os.path.isdir(TOKENIZER_DIR):
        pytest.skip("set DYN_TEST_KIMI_K3_TOKENIZER to a Kimi-K3 model directory")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=True)


def run(tokenizer, batch_size: int = 4) -> list[dict]:
    post = SglangStreamingPostProcessor(
        tokenizer=tokenizer,
        tool_call_parser=FunctionCallParser(tools=TOOLS, tool_call_parser="kimi_k3"),
        reasoning_parser=None,
        tool_call_parser_name="kimi_k3",
    )
    token_ids = tokenizer.encode(OUTPUT, add_special_tokens=False)
    choices = []
    for start in range(0, len(token_ids), batch_size):
        last = start + batch_size >= len(token_ids)
        choice = post.process_output(
            {"token_ids": token_ids[start : start + batch_size], "finish_reason": "stop" if last else None}
        )
        if choice:
            choices.append(choice)
    return choices


def calls_of(choices: list[dict]) -> list[tuple[bool, dict]]:
    """(is the finishing chunk, tool_call delta) for every tool_call delta, in order."""
    return [
        (choice["finish_reason"] is not None, tc)
        for choice in choices
        for tc in choice["delta"].get("tool_calls") or []
    ]


def assembled(calls: list[tuple[bool, dict]]) -> dict:
    assert {tc["index"] for _, tc in calls} == {0}
    headers = [tc for _, tc in calls if "id" in tc]
    assert len(headers) == 1 and headers[0]["function"]["name"] == "CallMcpTool"
    return json.loads("".join(tc["function"].get("arguments", "") for _, tc in calls))


def test_arguments_stream_before_finish(tokenizer, monkeypatch):
    monkeypatch.setenv(STREAM_TOOL_CALLS_ENV, "1")
    choices = run(tokenizer)
    calls = calls_of(choices)
    assert assembled(calls) == {"server": "fs", "toolName": "write_file", "arguments": ARGUMENTS}
    early = [tc for is_final, tc in calls if not is_final]
    assert "id" in early[0], "the header goes out before finish"
    # Fragments that fall inside the nested "contents" string, located in the assembled arguments.
    full = "".join(tc["function"].get("arguments", "") for _, tc in calls)
    start = full.index('"contents": "') + len('"contents": "')
    end = start + len(CONTENTS)
    pos, inside = 0, []
    for tc in early:
        piece = tc["function"].get("arguments", "")
        if piece and pos < end and pos + len(piece) > start:
            inside.append(piece)
        pos += len(piece)
    assert len(inside) >= 2, "the nested contents string arrives in several increments"
    assert choices[-1]["finish_reason"] == "tool_calls"
    assert not any(choice["delta"].get("content") for choice in choices)


def test_default_still_emits_the_call_whole_at_finish(tokenizer, monkeypatch):
    monkeypatch.delenv(STREAM_TOOL_CALLS_ENV, raising=False)
    choices = run(tokenizer)
    calls = calls_of(choices)
    assert all(is_final for is_final, _ in calls) and len(calls) == 1
    assert assembled(calls) == {"server": "fs", "toolName": "write_file", "arguments": ARGUMENTS}
    assert choices[-1]["finish_reason"] == "tool_calls"
