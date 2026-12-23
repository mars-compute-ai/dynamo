import copy
import os
import pytest
from dynamo.frontend.sglang_kimi_k3 import KimiK3Request
from dynamo.frontend.sglang_prepost import preprocess_chat_request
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
