import asyncio
import copy
import os
import pytest
from dynamo.llm.exceptions import InvalidArgument
from dynamo.frontend.sglang_kimi_k3 import KimiK3Request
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
    """A request context carrying only metadata."""

    def __init__(self, map_metadata: dict[str, str]) -> None:
        self.metadata = map_metadata


@pytest.mark.parametrize(
    "map_fields",
    [
        {"temperature": 0.5},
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
        {"temperature": 0.3, "chat_template_args": THINKING_OFF_ARGS},
        {"temperature": 0, "reasoning_effort": "none"},
        {},
    ],
)
def test_chat_sampling_within_the_vendor_rule_passes(map_fields):
    KimiK3Request().adapt(chat(**map_fields))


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
        await processor.generator(chat(temperature=0.5), context=None).__anext__()

    with pytest.raises(InvalidArgument, match="'temperature' is fixed to 1.0"):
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
