import asyncio
import copy
import json
import os
import re
import pytest
from _routed_engine_fakes import FakeRoutedEngine
from dynamo.llm.exceptions import InvalidArgument
from dynamo.frontend.sglang_kimi_k3 import KimiK3Request, KimiK3Usage
from dynamo.frontend.sglang_prepost import preprocess_chat_request
from dynamo.frontend.sglang_processor import SglangProcessor
from dynamo.frontend.sglang_prompt_renderer import build_prompt_renderer

pytestmark = [pytest.mark.unit, pytest.mark.sglang, pytest.mark.gpu_0]

TOKENIZER_DIR = os.environ.get("DYN_TEST_KIMI_K3_TOKENIZER", "")
PARSER_NAME = "kimi_k3"
MODEL = "kimi-k3.1-pro"
LIST_HI = [{"role": "user", "content": "hi"}]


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


def chat(**map_fields) -> dict:
    """A chat request as the HTTP layer hands it over, with the given fields."""
    request = {"model": MODEL, "messages": copy.deepcopy(LIST_HI)}
    request.update(map_fields)
    return request


def prompt_ids(tokenizer, request: dict) -> list[int]:
    """The prompt ids of a request after the vendor API is applied to it."""
    KimiK3Request().adapt(request)
    return preprocess_chat_request(
        request,
        tokenizer=tokenizer,
        tool_call_parser_name=PARSER_NAME,
        reasoning_parser_name=PARSER_NAME,
        prompt_renderer=build_prompt_renderer(
            tokenizer,
            tool_call_parser_name=PARSER_NAME,
            reasoning_parser_name=PARSER_NAME,
        ),
    ).prompt_token_ids


def prompt_text(tokenizer, request: dict) -> str:
    """The rendered prompt of a request after the vendor API is applied to it."""
    return tokenizer.decode(prompt_ids(tokenizer, request))


@pytest.mark.parametrize(
    ("effort", "rendered"),
    [("minimal", "low"), ("medium", "high"), ("xhigh", "max"), ("low", "low")],
)
def test_effort_alias_renders_its_tier(tokenizer, effort, rendered):
    request = chat(
        reasoning_effort=effort,
        chat_template_args={"reasoning_effort": effort, "thinking": True},
    )
    assert f"thinking_effort={rendered}`" in prompt_text(tokenizer, request)
    assert request["reasoning_effort"] == rendered


def test_template_thinking_effort_alias(tokenizer):
    request = chat(chat_template_kwargs={"thinking_effort": "medium"})
    assert "thinking_effort=high`" in prompt_text(tokenizer, request)


def test_template_thinking_effort_none_turns_thinking_off(tokenizer):
    request = chat(chat_template_kwargs={"thinking_effort": "none"})
    text = prompt_text(tokenizer, request)
    assert "thinking_effort" not in text
    assert text.endswith("<|open|>response<|sep|>")


THINKING_OFF_ARGS = {"thinking": False, "enable_thinking": False, "thinking_mode": "disabled"}


class FakeContext:
    """A request context carrying metadata, recording response headers until committed."""

    def __init__(self, map_metadata: dict[str, str], num_header_calls: int = 1 << 30) -> None:
        self.metadata = map_metadata
        self.map_headers: dict[str, str] = {}
        self.num_header_calls = num_header_calls

    def set_response_header(self, name: str, value: str) -> bool:
        """Record a header while the response is not committed."""
        if self.num_header_calls <= 0:
            return False
        self.num_header_calls -= 1
        self.map_headers[name] = value
        return True

    def id(self) -> str:
        """The request id."""
        return "test-request"

    def is_stopped(self) -> bool:
        """Never stopped."""
        return False

    def is_killed(self) -> bool:
        """Never killed."""
        return False


@pytest.mark.parametrize(
    "map_fields",
    [
        {"temperature": 1.1},
        {"temperature": -0.1},
        {"top_p": 0.5},
        {"n": 2},
        {"presence_penalty": 1},
        {"frequency_penalty": 0.5},
        {"temperature": 1.5, "chat_template_args": THINKING_OFF_ARGS},
        {"top_p": 1, "chat_template_args": THINKING_OFF_ARGS},
        {"temperature": True},
    ],
)
def test_chat_sampling_outside_the_vendor_rule_is_refused(map_fields):
    with pytest.raises(InvalidArgument):
        KimiK3Request().adapt(chat(**map_fields))


@pytest.mark.parametrize(
    "map_fields",
    [
        {"temperature": 1, "top_p": 0.95, "n": 1, "presence_penalty": 0},
        # 0.95 as the HTTP layer's 32-bit float hands it over
        {"top_p": 0.949999988079071},
        {"temperature": 0.3, "chat_template_args": THINKING_OFF_ARGS},
        {"temperature": 0, "reasoning_effort": "none"},
        {},
    ],
)
def test_chat_sampling_within_the_vendor_rule_passes(map_fields):
    KimiK3Request().adapt(chat(**map_fields))


def test_thinking_temperature_in_range_passes_and_samples_at_one():
    request = chat(temperature=0.6)
    KimiK3Request().adapt(request)
    assert request["temperature"] == 1.0


def test_mc08_sampling_mode_holds_thinking_temperature_at_one(monkeypatch):
    monkeypatch.setenv(KimiK3Request.SAMPLING_MODE_ENV, KimiK3Request.SAMPLING_MODE_MC08)
    with pytest.raises(InvalidArgument, match="'temperature' is fixed to 1.0"):
        KimiK3Request().adapt(chat(temperature=0.5))
    KimiK3Request().adapt(chat(temperature=1.0))


def test_messages_sampling_is_not_held_to_the_chat_rule():
    KimiK3Request().adapt(
        chat(temperature=0.5),
        protocol=KimiK3Request.PROTOCOL_MESSAGES,
    )


def test_protocol_comes_from_the_context_metadata():
    assert KimiK3Request.protocol_of(None) == KimiK3Request.PROTOCOL_CHAT
    context = FakeContext({KimiK3Request.PROTOCOL_METADATA_KEY: "responses"})
    assert KimiK3Request.protocol_of(context) == KimiK3Request.PROTOCOL_RESPONSES


def test_processor_refuses_before_preprocessing(tokenizer):
    processor = SglangProcessor.__new__(SglangProcessor)
    processor.prompt_renderer = build_prompt_renderer(
        tokenizer,
        tool_call_parser_name=PARSER_NAME,
        reasoning_parser_name=PARSER_NAME,
    )
    processor.kimi_k3_request = KimiK3Request()

    async def first_item() -> None:
        await processor.generator(chat(temperature=1.5), context=None).__anext__()

    with pytest.raises(InvalidArgument, match="'temperature' must be in"):
        asyncio.run(first_item())


def test_sampling_defaults_fill_what_the_request_leaves_out():
    request = chat()
    KimiK3Request().adapt(request)
    assert request["top_p"] == KimiK3Request.TOP_P_DEFAULT
    assert request.get("temperature") is None
    off = chat(chat_template_args=dict(THINKING_OFF_ARGS))
    KimiK3Request().adapt(off)
    assert off["temperature"] == KimiK3Request.THINKING_OFF_TEMPERATURE_DEFAULT


def test_sampling_defaults_keep_stated_values():
    request = chat(temperature=0.2, chat_template_args=dict(THINKING_OFF_ARGS))
    KimiK3Request().adapt(request)
    assert request["temperature"] == 0.2
    messages = chat(temperature=0.7, top_p=0.5)
    KimiK3Request().adapt(
        messages,
        protocol=KimiK3Request.PROTOCOL_MESSAGES,
    )
    assert (messages["temperature"], messages["top_p"]) == (0.7, 0.5)


WINDOW = 1040384


def test_output_cap_defaults_to_the_vendor_value():
    request = chat()
    KimiK3Request().adapt(request)
    assert request["max_tokens"] == KimiK3Request.MAX_TOKENS_DEFAULT
    stated = chat(max_completion_tokens=7)
    KimiK3Request().adapt(stated)
    assert stated.get("max_tokens") is None


@pytest.mark.parametrize(
    ("num_prompt_tokens", "max_tokens", "expected"),
    [
        (100, 131072, 131072),
        (100, None, None),
        (1_000_000, 131072, WINDOW - 1_000_000 - 1),
        (WINDOW - 2, 5, 1),
    ],
)
def test_output_cap_fits_the_window(num_prompt_tokens, max_tokens, expected):
    assert (
        KimiK3Request.fit_output_cap(
            num_prompt_tokens=num_prompt_tokens,
            max_tokens=max_tokens,
            window=WINDOW,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("num_prompt_tokens", "max_tokens", "message"),
    [
        (WINDOW - 1, 5, "maximum input length"),
        (WINDOW + 10, None, "maximum input length"),
        (100, WINDOW + 1, "maximum context length"),
    ],
)
def test_output_cap_that_cannot_fit_is_refused(num_prompt_tokens, max_tokens, message):
    with pytest.raises(InvalidArgument, match=message):
        KimiK3Request.fit_output_cap(
            num_prompt_tokens=num_prompt_tokens,
            max_tokens=max_tokens,
            window=WINDOW,
        )


CONTRACT_WINDOW = 1048576


@pytest.mark.parametrize(
    ("num_prompt_tokens", "is_refused"),
    [
        (1048570, False),
        (1048571, True),
    ],
)
def test_input_past_the_contract_limit_is_refused(num_prompt_tokens, is_refused):
    if not is_refused:
        assert (
            KimiK3Request.fit_output_cap(
                num_prompt_tokens=num_prompt_tokens,
                max_tokens=None,
                window=CONTRACT_WINDOW,
            )
            is None
        )
        return
    with pytest.raises(InvalidArgument, match="maximum input length is 1048570 tokens"):
        KimiK3Request.fit_output_cap(
            num_prompt_tokens=num_prompt_tokens,
            max_tokens=None,
            window=CONTRACT_WINDOW,
        )


LIST_T1_TAIL = [163587, 39964, 163589, 163588, 39964, 163589, 163587, 12092, 163589]


def test_thinking_off_prompt_opens_an_empty_think_block(tokenizer):
    list_ids = prompt_ids(tokenizer, chat(chat_template_args=dict(THINKING_OFF_ARGS)))
    assert list_ids[-len(LIST_T1_TAIL) :] == LIST_T1_TAIL
    assert tokenizer.decode(list_ids).endswith(
        "<|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>"
    )


def test_thinking_on_prompt_is_unchanged(tokenizer):
    text = prompt_text(tokenizer, chat())
    assert text.endswith('role="assistant"<|sep|><|open|>think<|sep|>')


EOS_TOKEN_IDS = [163586]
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


def serve(
    tokenizer,
    request: dict,
    output: str,
    map_usage: dict | None = None,
    batch_tokens: int = 1,
    context: object = None,
) -> tuple[list[dict], FakeRoutedEngine]:
    """The chat chunks the processor yields for a request the engine answers with output."""
    list_ids = encode_with_markers(tokenizer, output)
    list_items = []
    for start in range(0, len(list_ids), batch_tokens):
        is_last = start + batch_tokens >= len(list_ids)
        item = {
            "token_ids": list_ids[start : start + batch_tokens],
            "finish_reason": "stop" if is_last else None,
            "log_probs": [-0.5] * len(list_ids[start : start + batch_tokens]),
        }
        if is_last and map_usage is not None:
            item["completion_usage"] = map_usage
        list_items.append(item)
    routed_engine = FakeRoutedEngine(items=list_items)
    processor = SglangProcessor(
        tokenizer=tokenizer,
        routed_engine=routed_engine,
        tool_call_parser_name=PARSER_NAME,
        reasoning_parser_name=PARSER_NAME,
        eos_token_ids=EOS_TOKEN_IDS,
        prompt_renderer=build_prompt_renderer(
            tokenizer,
            tool_call_parser_name=PARSER_NAME,
            reasoning_parser_name=PARSER_NAME,
        ),
        context_length=WINDOW,
    )

    async def collect() -> list[dict]:
        return [item async for item in processor.generator(request, context=context)]

    list_envelopes = asyncio.run(collect())
    return [envelope["data"] for envelope in list_envelopes if "data" in envelope], routed_engine


def test_usage_bills_the_prompt_without_stub_and_empty_think_block(tokenizer):
    request = chat(chat_template_args=dict(THINKING_OFF_ARGS))
    list_ids = prompt_ids(tokenizer, copy.deepcopy(request))
    num_prompt = len(list_ids)
    list_chunks, _ = serve(
        tokenizer,
        request,
        "Hello<|close|>response<|sep|><|close|>message<|sep|>",
        map_usage={
            "prompt_tokens": num_prompt,
            "prompt_tokens_details": {"cached_tokens": num_prompt},
        },
    )
    usage = list_chunks[-1]["usage"]
    assert usage["prompt_tokens"] == num_prompt - 9
    assert usage["prompt_tokens_details"]["cached_tokens"] == num_prompt - 9
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_thinking_on_usage_leaves_out_the_stub_only(tokenizer):
    list_ids = prompt_ids(tokenizer, chat())
    assert KimiK3Usage.unbilled_tokens(list_ids) == 3
    assert KimiK3Usage.unbilled_tokens([1, 2, 3]) == 0


def test_thinking_off_answer_carries_no_reasoning(tokenizer):
    list_chunks, _ = serve(
        tokenizer,
        chat(chat_template_args=dict(THINKING_OFF_ARGS)),
        "<|open|>think<|sep|>hidden plan<|close|>think<|sep|><|open|>response<|sep|>Hi"
        "<|close|>response<|sep|><|close|>message<|sep|>",
    )
    list_deltas = [chunk["choices"][0]["delta"] for chunk in list_chunks if chunk["choices"]]
    assert not any(delta.get("reasoning_content") for delta in list_deltas)
    assert "Hi" in "".join(delta.get("content") or "" for delta in list_deltas)


def test_thinking_on_answer_keeps_reasoning(tokenizer):
    list_chunks, _ = serve(
        tokenizer,
        chat(),
        "plan<|close|>think<|sep|><|open|>response<|sep|>Hi<|close|>response<|sep|>",
    )
    list_deltas = [chunk["choices"][0]["delta"] for chunk in list_chunks if chunk["choices"]]
    assert "plan" in "".join(delta.get("reasoning_content") or "" for delta in list_deltas)


def weather_tool(name: str = "get_weather") -> dict:
    """A chat function tool named name."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }


@pytest.mark.parametrize(
    ("map_fields", "message"),
    [
        ({"tools": [weather_tool("1bad")]}, "tools\\[0\\].function.name"),
        ({"tools": [weather_tool("a" * 129)]}, "at most 128"),
        ({"tools": [weather_tool(), weather_tool()]}, "Duplicate tool name"),
        (
            {
                "tools": [weather_tool()],
                "messages": [
                    {"role": "system", "content": "", "tools": [weather_tool()]},
                    {"role": "user", "content": "hi"},
                ],
            },
            "Duplicate tool name",
        ),
        (
            {"messages": [{"role": "user", "content": "hi", "tools": [weather_tool()]}]},
            "only be declared in a system message",
        ),
        (
            {
                "messages": [
                    {"role": "system", "content": "be brief", "tools": [weather_tool()]},
                    {"role": "user", "content": "hi"},
                ]
            },
            "must have empty content",
        ),
    ],
)
def test_tool_declarations_outside_the_vendor_rule_are_refused(map_fields, message):
    with pytest.raises(InvalidArgument, match=message):
        KimiK3Request().adapt(chat(**map_fields))


def test_tools_within_the_vendor_rule_pass():
    KimiK3Request().adapt(
        chat(
            tools=[weather_tool("get-weather_2")],
            messages=[
                {"role": "system", "content": None, "tools": [weather_tool("search")]},
                {"role": "user", "content": "hi"},
            ],
        )
    )


def partial_chat() -> dict:
    """A chat request whose last assistant message is partial."""
    return chat(
        messages=[
            {"role": "user", "content": "Count to five."},
            {"role": "assistant", "content": "One, two,", "partial": True},
        ],
        reasoning_effort="max",
    )


def test_partial_assistant_is_continued_in_the_response_channel(tokenizer):
    request = partial_chat()
    text = prompt_text(tokenizer, request)
    assert request["continue_final_message"] is True
    assert text.endswith(
        "<|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>One, two,"
    )
    assert text.count("One, two,") == 1
    assert "thinking_effort" not in text


def test_partial_continuation_is_answer_text(tokenizer):
    list_chunks, _ = serve(
        tokenizer,
        partial_chat(),
        " three<|close|>response<|sep|><|close|>message<|sep|>",
    )
    list_deltas = [chunk["choices"][0]["delta"] for chunk in list_chunks if chunk["choices"]]
    assert "".join(delta.get("content") or "" for delta in list_deltas) == " three"
    assert not any(delta.get("reasoning_content") for delta in list_deltas)


def test_assistant_without_partial_is_not_continued(tokenizer):
    request = partial_chat()
    request["messages"][-1].pop("partial")
    text = prompt_text(tokenizer, request)
    assert "continue_final_message" not in request
    assert text.endswith("<|open|>think<|sep|>")


KIMI_CALL_ID_PATTERN = re.compile(r"^get_weather_(\d+)_[0-9a-f]{8}$")
WEATHER_CALL_OUTPUT = (
    "I'll check.<|close|>response<|sep|>"
    "<|open|>tools<|sep|>"
    '<|open|>call tool="get_weather" index="1"<|sep|>'
    '<|open|>argument key="city" type="string"<|sep|>Paris<|close|>argument<|sep|>'
    "<|close|>call<|sep|>"
    "<|close|>tools<|sep|>"
)


@pytest.mark.parametrize("num_history_calls", [0, 2])
def test_tool_call_ids_take_the_kimi_form(tokenizer, num_history_calls):
    list_messages = [{"role": "user", "content": "Weather in Paris?"}]
    if num_history_calls:
        list_messages += (
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"get_weather_{index}_00000000",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'},
                        }
                        for index in range(num_history_calls)
                    ],
                },
            ]
            + [
                {
                    "role": "tool",
                    "tool_call_id": f"get_weather_{index}_00000000",
                    "content": "sunny",
                }
                for index in range(num_history_calls)
            ]
            + [{"role": "user", "content": "And Paris?"}]
        )
    request = chat(messages=list_messages, tools=[weather_tool()], tool_choice="auto")
    request.update(chat_template_args=dict(THINKING_OFF_ARGS))
    list_chunks, _ = serve(tokenizer, request, WEATHER_CALL_OUTPUT)
    list_ids = [
        call["id"]
        for chunk in list_chunks
        for choice in chunk["choices"]
        for call in (choice.get("delta") or {}).get("tool_calls") or []
        if call.get("id")
    ]
    assert len(list_ids) == 1
    match = KIMI_CALL_ID_PATTERN.match(list_ids[0])
    assert match and int(match.group(1)) == num_history_calls


def test_render_only_answers_with_the_prompt_without_a_worker(tokenizer):
    request = chat(nvext={"extra_fields": ["prompt_token_ids"]})
    list_ids = prompt_ids(tokenizer, copy.deepcopy(request))
    context = FakeContext({SglangProcessor.RENDER_ONLY_METADATA_KEY: "tokenize"})
    list_chunks, routed_engine = serve(tokenizer, request, "unused", context=context)
    assert routed_engine.requests == []
    assert len(list_chunks) == 1
    assert list_chunks[0]["nvext"]["prompt_token_ids"] == list_ids
    assert list_chunks[0]["usage"]["prompt_tokens"] == len(list_ids) - 3
    assert list_chunks[0]["usage"]["completion_tokens"] == 0


def test_render_only_count_states_no_ids_unless_asked(tokenizer):
    context = FakeContext({SglangProcessor.RENDER_ONLY_METADATA_KEY: "count_tokens"})
    list_chunks, routed_engine = serve(tokenizer, chat(), "unused", context=context)
    assert routed_engine.requests == []
    assert "nvext" not in list_chunks[0]
    assert list_chunks[0]["usage"]["prompt_tokens"] == len(prompt_ids(tokenizer, chat())) - 3


def test_usage_states_cached_and_written_tokens(tokenizer):
    list_chunks, _ = serve(
        tokenizer,
        chat(),
        "plan<|close|>think<|sep|><|open|>response<|sep|>Hi<|close|>response<|sep|>",
        map_usage={"prompt_tokens": 50},
    )
    details = list_chunks[-1]["usage"]["prompt_tokens_details"]
    assert details == {"cached_tokens": 0, "cache_write_tokens": 0}


def test_usage_headers_state_the_billed_prompt(tokenizer):
    request = chat(chat_template_args=dict(THINKING_OFF_ARGS))
    num_prompt = len(prompt_ids(tokenizer, copy.deepcopy(request)))
    context = FakeContext({})
    serve(
        tokenizer,
        request,
        "Hello<|close|>response<|sep|><|close|>message<|sep|>",
        map_usage={"prompt_tokens": num_prompt, "prompt_tokens_details": {"cached_tokens": 8}},
        context=context,
    )
    assert context.map_headers == {
        "x-msh-usage-prompt-tokens": str(num_prompt - 9),
        "x-msh-usage-cached-tokens": "8",
    }


def test_usage_headers_are_set_before_the_first_chunk(tokenizer):
    context = FakeContext({}, num_header_calls=2)
    list_chunks, _ = serve(
        tokenizer,
        chat(),
        "plan<|close|>think<|sep|><|open|>response<|sep|>Hi<|close|>response<|sep|>",
        context=context,
    )
    assert list_chunks
    num_prompt = len(prompt_ids(tokenizer, chat()))
    assert context.map_headers == {
        "x-msh-usage-prompt-tokens": str(num_prompt - 3),
        "x-msh-usage-cached-tokens": "0",
    }


def test_usage_headers_are_set_before_the_engine_answers(tokenizer):
    context = FakeContext({})
    request = chat(stream=True)
    list_chunks, _ = serve(tokenizer, request, "", context=context)
    assert not list_chunks
    num_prompt = len(prompt_ids(tokenizer, chat()))
    assert context.map_headers == {
        "x-msh-usage-prompt-tokens": str(num_prompt - 3),
        "x-msh-usage-cached-tokens": "0",
    }


def test_stop_strings_match_the_answer_only(tokenizer):
    list_chunks, routed_engine = serve(
        tokenizer,
        chat(stop=["STOP"]),
        "I might say STOP here.<|close|>think<|sep|><|open|>response<|sep|>Go on. STOP now"
        "<|close|>response<|sep|>",
    )
    list_deltas = [chunk["choices"][0]["delta"] for chunk in list_chunks if chunk["choices"]]
    assert (
        "".join(d.get("reasoning_content") or "" for d in list_deltas) == "I might say STOP here."
    )
    assert "".join(d.get("content") or "" for d in list_deltas) == "Go on. "
    assert routed_engine.requests[0]["stop_conditions"]["stop"] == []


@pytest.mark.parametrize("batch_tokens", [1, 7, 64])
def test_stop_strings_match_the_answer_only_in_any_batch(tokenizer, batch_tokens):
    list_chunks, _ = serve(
        tokenizer,
        chat(stop=["STOP"]),
        "I might say STOP here.<|close|>think<|sep|><|open|>response<|sep|>Go on. STOP now"
        "<|close|>response<|sep|>",
        batch_tokens=batch_tokens,
    )
    list_deltas = [chunk["choices"][0]["delta"] for chunk in list_chunks if chunk["choices"]]
    assert (
        "".join(d.get("reasoning_content") or "" for d in list_deltas) == "I might say STOP here."
    )
    assert "".join(d.get("content") or "" for d in list_deltas) == "Go on. "
    assert list_chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_stop_strings_match_from_the_start_with_thinking_off(tokenizer):
    list_chunks, _ = serve(
        tokenizer,
        chat(stop=["STOP"], chat_template_args=dict(THINKING_OFF_ARGS)),
        "Go STOP now<|close|>response<|sep|>",
    )
    list_deltas = [chunk["choices"][0]["delta"] for chunk in list_chunks if chunk["choices"]]
    assert "".join(d.get("content") or "" for d in list_deltas) == "Go "


def internal_request(**map_fields) -> dict:
    """A streamed chat request asking for internal content."""
    return chat(stream=True, stream_options={"include_internal_content": True}, **map_fields)


@pytest.mark.parametrize("batch_tokens", [1, 5])
def test_internal_content_carries_every_token_once(tokenizer, batch_tokens):
    output = "plan<|close|>think<|sep|><|open|>response<|sep|>Hi there<|close|>response<|sep|>"
    list_chunks, routed_engine = serve(
        tokenizer,
        internal_request(),
        output,
        batch_tokens=batch_tokens,
    )
    list_parts = [
        part
        for chunk in list_chunks
        for choice in chunk["choices"]
        for part in choice.get("internal_content") or []
    ]
    list_ids = [token_id for part in list_parts for token_id in part["token_ids"]]
    list_logprobs = [logprob for part in list_parts for logprob in part["logprobs"]]
    assert list_ids == [163587, 39964, 163589] + encode_with_markers(tokenizer, output)
    assert list_logprobs == [-9999.0] * 3 + [-0.5] * (len(list_ids) - 3)
    assert all(part["token_ids"] for part in list_parts)
    assert not any(choice.get("logprobs") for chunk in list_chunks for choice in chunk["choices"])
    assert routed_engine.requests[0]["output_options"]["logprobs"] == 0


def test_internal_content_opens_the_response_channel_with_thinking_off(tokenizer):
    list_chunks, _ = serve(
        tokenizer,
        internal_request(chat_template_args=dict(THINKING_OFF_ARGS)),
        "Hi<|close|>response<|sep|>",
    )
    first = next(
        choice["internal_content"][0]
        for chunk in list_chunks
        for choice in chunk["choices"]
        if choice.get("internal_content")
    )
    assert first["token_ids"][:3] == [163587, 12092, 163589]


def test_internal_content_only_when_asked(tokenizer):
    list_chunks, routed_engine = serve(tokenizer, chat(stream=True), "plan<|close|>think<|sep|>Hi")
    assert not any(
        "internal_content" in choice for chunk in list_chunks for choice in chunk["choices"]
    )
    assert routed_engine.requests[0]["output_options"]["logprobs"] is None


def test_adapting_leaves_template_arguments_alone_when_none_are_needed():
    request = chat(reasoning_effort="medium")
    KimiK3Request().adapt(request)
    assert "chat_template_kwargs" not in request
    assert "chat_template_args" not in request


def test_usage_counts_the_thinking_tokens(tokenizer):
    thinking = "17 times 23 is 391.<|close|>think<|sep|>"
    list_chunks, _ = serve(
        tokenizer,
        chat(),
        thinking + "<|open|>response<|sep|>391<|close|>response<|sep|>",
        map_usage={"prompt_tokens": 40},
        batch_tokens=4,
    )
    details = list_chunks[-1]["usage"]["completion_tokens_details"]
    assert details == {"reasoning_tokens": len(encode_with_markers(tokenizer, thinking))}


def test_usage_counts_no_thinking_tokens_with_thinking_off(tokenizer):
    list_chunks, _ = serve(
        tokenizer,
        chat(chat_template_args=dict(THINKING_OFF_ARGS)),
        "Hello there<|close|>response<|sep|>",
        map_usage={"prompt_tokens": 40},
    )
    assert list_chunks[-1]["usage"]["completion_tokens_details"] == {"reasoning_tokens": 0}


LIST_INCREMENT_KEYS = ("content", "reasoning_content", "tool_calls")
THINKING_OUTPUT = (
    "17 times 23 is 391.<|close|>think<|sep|><|open|>response<|sep|>391<|close|>response<|sep|>"
)


def choice_frames(list_chunks: list[dict]) -> list[dict]:
    """The choices of the frames that carry one."""
    return [chunk["choices"][0] for chunk in list_chunks if chunk["choices"]]


@pytest.mark.parametrize("batch_tokens", [1, 64])
def test_stream_opens_with_a_role_only_frame(tokenizer, batch_tokens):
    list_chunks, _ = serve(
        tokenizer,
        chat(stream=True, chat_template_args=dict(THINKING_OFF_ARGS)),
        "Hello there<|close|>response<|sep|>",
        batch_tokens=batch_tokens,
    )
    first = choice_frames(list_chunks)[0]
    assert first["delta"] == {"role": "assistant", "content": ""}
    assert first["finish_reason"] is None
    assert first["logprobs"] is None
    assert all("role" not in choice["delta"] for choice in choice_frames(list_chunks)[1:])


@pytest.mark.parametrize("batch_tokens", [1, 64])
def test_stream_ends_with_an_empty_delta_and_the_choice_usage(tokenizer, batch_tokens):
    list_chunks, _ = serve(
        tokenizer,
        chat(stream=True, chat_template_args=dict(THINKING_OFF_ARGS)),
        "Hello there<|close|>response<|sep|>",
        map_usage={"prompt_tokens": 40, "prompt_tokens_details": {"cached_tokens": 8}},
        batch_tokens=batch_tokens,
    )
    list_choices = choice_frames(list_chunks)
    end = list_choices[-1]
    assert end["delta"] == {}
    assert end["finish_reason"] == "stop"
    assert [choice["finish_reason"] for choice in list_choices].count("stop") == 1
    assert end["usage"]["prompt_tokens"] == 40 - 9
    assert end["usage"]["prompt_tokens_details"]["cached_tokens"] == 8
    assert end["usage"]["completion_tokens_details"] == {"reasoning_tokens": 0}
    assert all("usage" not in chunk for chunk in list_chunks)
    assert all(chunk["choices"] for chunk in list_chunks)


def test_stream_summary_frame_only_with_include_usage(tokenizer):
    request = chat(
        stream=True,
        stream_options={"include_usage": True},
        chat_template_args=dict(THINKING_OFF_ARGS),
    )
    list_chunks, _ = serve(
        tokenizer,
        request,
        "Hello there<|close|>response<|sep|>",
        map_usage={"prompt_tokens": 40},
    )
    summary = list_chunks[-1]
    assert summary["choices"] == []
    assert summary["usage"] == list_chunks[-2]["choices"][0]["usage"]
    for key in ("id", "created", "model", "object"):
        assert summary[key] == list_chunks[0][key]
    assert all("usage" not in chunk for chunk in list_chunks[:-1])


@pytest.mark.parametrize("batch_tokens", [1, 64])
def test_stream_frames_carry_one_kind_of_increment(tokenizer, batch_tokens):
    list_chunks, _ = serve(tokenizer, chat(stream=True), THINKING_OUTPUT, batch_tokens=batch_tokens)
    list_choices = choice_frames(list_chunks)
    list_kinds = []
    for choice in list_choices[1:-1]:
        list_present = [key for key in LIST_INCREMENT_KEYS if key in choice["delta"]]
        assert len(list_present) == 1, choice
        list_kinds.append(list_present[0])
    boundary = next(
        position
        for position, choice in enumerate(list_choices)
        if choice["delta"].get("reasoning_content") == ""
    )
    assert all(
        not choice["delta"].get("content") for choice in list_choices[:boundary]
    ), list_choices
    assert all(
        "reasoning_content" not in choice["delta"] for choice in list_choices[boundary + 1 :]
    )
    assert "".join(choice["delta"].get("content") or "" for choice in list_choices) == "391"


@pytest.mark.parametrize("batch_tokens", [1, 64])
def test_stream_tool_call_header_has_empty_arguments(tokenizer, batch_tokens):
    request = chat(
        stream=True,
        tools=[weather_tool()],
        tool_choice="auto",
        chat_template_args=dict(THINKING_OFF_ARGS),
    )
    list_chunks, _ = serve(tokenizer, request, WEATHER_CALL_OUTPUT, batch_tokens=batch_tokens)
    list_calls = [
        call
        for choice in choice_frames(list_chunks)
        for call in choice["delta"].get("tool_calls") or []
    ]
    header = list_calls[0]
    assert header["function"] == {"name": "get_weather", "arguments": ""}
    assert header["type"] == "function" and header["id"]
    assert all(set(call) == {"index", "function"} for call in list_calls[1:])
    assert all(set(call["function"]) == {"arguments"} for call in list_calls[1:])
    arguments = "".join(call["function"]["arguments"] for call in list_calls)
    assert json.loads(arguments) == {"city": "Paris"}
    assert choice_frames(list_chunks)[-1]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("batch_tokens", [1, 5, 64])
def test_stream_internal_content_never_empty_and_complete(tokenizer, batch_tokens):
    list_chunks, _ = serve(
        tokenizer,
        internal_request(),
        THINKING_OUTPUT,
        batch_tokens=batch_tokens,
    )
    list_choices = choice_frames(list_chunks)
    assert list_choices[0]["internal_content"] == [
        {"token_ids": [163587, 39964, 163589], "logprobs": [-9999.0] * 3}
    ]
    list_ids = []
    for choice in list_choices:
        if any(choice["delta"].get(key) for key in LIST_INCREMENT_KEYS):
            assert choice.get("internal_content"), choice
        for part in choice.get("internal_content") or []:
            assert part["token_ids"]
            assert len(part["token_ids"]) == len(part["logprobs"])
            list_ids.extend(part["token_ids"])
    assert list_ids == [163587, 39964, 163589] + encode_with_markers(tokenizer, THINKING_OUTPUT)


def test_non_streamed_answer_keeps_its_chunks(tokenizer):
    list_chunks, _ = serve(
        tokenizer,
        chat(chat_template_args=dict(THINKING_OFF_ARGS)),
        "Hello there<|close|>response<|sep|>",
        map_usage={"prompt_tokens": 40},
    )
    assert list_chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    assert list_chunks[0]["choices"][0]["delta"].get("content")
    assert "usage" in list_chunks[-1]


def _tool(name: str) -> dict:
    """A function tool with one string parameter."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }


def test_system_message_tools_satisfy_required_and_reach_the_grammar(tokenizer):
    request = chat(
        messages=[
            {"role": "system", "content": "", "tools": [_tool("get_weather")]},
            {"role": "user", "content": "weather in Paris?"},
        ],
        tools=[_tool("get_stock_price")],
        tool_choice="required",
    )
    without_tools = copy.deepcopy(request)
    without_tools.pop("tools")
    KimiK3Request().adapt(request)
    result = preprocess_chat_request(
        request,
        tokenizer=tokenizer,
        tool_call_parser_name=PARSER_NAME,
        reasoning_parser_name=PARSER_NAME,
        prompt_renderer=build_prompt_renderer(
            tokenizer,
            tool_call_parser_name=PARSER_NAME,
            reasoning_parser_name=PARSER_NAME,
        ),
    )
    assert "get_weather" in str(result.guided_decoding)
    assert "get_stock_price" in str(result.guided_decoding)
    prompt = tokenizer.decode(result.prompt_token_ids)
    assert prompt.count("get_weather") == 1
    prompt_ids(tokenizer, without_tools)


def _prompt_text(tokenizer, request: dict) -> str:
    """The rendered prompt of a request after the vendor API is applied to it."""
    return tokenizer.decode(prompt_ids(tokenizer, request))


def _weather_history(arguments: str) -> list[dict]:
    """A turn whose assistant called get_weather with the given arguments string."""
    return [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_w",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_w", "content": "sunny"},
        {"role": "user", "content": "go on"},
    ]


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ('{"precision":1e2,"threshold":1.50}', "1e2"),
        ('{"options": { "unit" : "c" }}', '{ "unit" : "c" }'),
        ("123", "123"),
        ('{"location":"x"', '{"location":"x"'),
    ],
)
def test_history_tool_call_arguments_render_as_sent(tokenizer, arguments, fragment):
    request = chat(messages=_weather_history(arguments), tools=[_tool("get_weather")])
    assert fragment in _prompt_text(tokenizer, request)


def test_tool_declarations_carry_only_what_was_sent(tokenizer):
    sent = _tool("get_weather")
    strict = copy.deepcopy(sent)
    strict["function"]["name"] = "get_time"
    strict["function"]["strict"] = True
    prompt = _prompt_text(tokenizer, chat(tools=[sent, strict]))
    assert '"description":null' not in prompt
    assert prompt.count('"strict"') == 1


def test_tool_choice_none_keeps_tools_and_its_instruction(tokenizer):
    prompt = _prompt_text(tokenizer, chat(tools=[_tool("get_weather")], tool_choice="none"))
    assert "get_weather" in prompt
    assert "tool_choice=none" in prompt
    assert "tool_choice=none" in _prompt_text(tokenizer, chat(tool_choice="none"))


def test_required_with_only_system_message_tools_uses_the_tool_envelope(tokenizer):
    request = chat(
        messages=[
            {"role": "system", "content": "", "tools": [_tool("get_weather")]},
            {"role": "user", "content": "weather in Paris?"},
        ],
        tool_choice="required",
    )
    with_request_tools = copy.deepcopy(request)
    with_request_tools["messages"][0].pop("tools")
    with_request_tools["messages"][0]["content"] = "You are helpful."
    with_request_tools["tools"] = [_tool("get_weather")]
    list_results = []
    for each in (request, with_request_tools):
        KimiK3Request().adapt(each)
        list_results.append(
            preprocess_chat_request(
                each,
                tokenizer=tokenizer,
                tool_call_parser_name=PARSER_NAME,
                reasoning_parser_name=PARSER_NAME,
                structural_tag_mode="on",
                prompt_renderer=build_prompt_renderer(
                    tokenizer,
                    tool_call_parser_name=PARSER_NAME,
                    reasoning_parser_name=PARSER_NAME,
                ),
            )
        )
    dynamic, declared = list_results
    assert dynamic.guided_decoding is not None
    assert set(dynamic.guided_decoding) == set(declared.guided_decoding)
    assert "get_weather" in str(dynamic.guided_decoding)


def test_stream_parsers_know_system_message_tools(tokenizer):
    processor = SglangProcessor.__new__(SglangProcessor)
    processor.prompt_renderer = build_prompt_renderer(
        tokenizer,
        tool_call_parser_name=PARSER_NAME,
        reasoning_parser_name=PARSER_NAME,
    )
    request = chat(
        messages=[
            {"role": "system", "content": "", "tools": [_tool("get_weather")]},
            {"role": "user", "content": "weather in Paris?"},
        ],
        tools=[_tool("get_stock_price")],
    )
    list_names = [tool.function.name for tool in processor._callable_tools(request)]
    assert list_names == ["get_stock_price", "get_weather"]
