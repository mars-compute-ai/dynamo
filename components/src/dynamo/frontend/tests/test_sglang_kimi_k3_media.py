import os
import pytest
from dynamo.frontend.sglang_prompt_renderer import KimiK3PromptRenderer

pytestmark = [pytest.mark.unit, pytest.mark.sglang, pytest.mark.gpu_0]

TOKENIZER_DIR = os.environ.get("DYN_TEST_KIMI_K3_TOKENIZER", "")
MEDIA_PAD = "<|media_pad|>"
PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQ"
    "GAhKmMIQAAAABJRU5ErkJggg=="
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


def render(tokenizer, list_messages: list[dict]) -> list[int]:
    """The prompt ids the K3 renderer produces for a plain chat request."""
    return KimiK3PromptRenderer(tokenizer).render(
        {"messages": list_messages},
        messages=list_messages,
        template_tools=None,
        resolved_responses_template=None,
    )


def test_each_image_gets_one_media_slot(tokenizer):
    list_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What color is this image?"},
                {"type": "image_url", "image_url": {"url": PNG, "detail": "auto"}},
                {"type": "image_url", "image_url": PNG},
            ],
        },
    ]
    list_ids = render(tokenizer, list_messages)
    assert list_ids.count(tokenizer.convert_tokens_to_ids(MEDIA_PAD)) == 2
    assert "What color is this image?" in tokenizer.decode(list_ids)


def test_image_in_a_tool_message_gets_a_slot(tokenizer):
    list_messages = [
        {"role": "user", "content": "Take a screenshot."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "functions.screenshot:0",
                    "type": "function",
                    "function": {"name": "screenshot", "arguments": "{}"},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "functions.screenshot:0",
            "content": [{"type": "image_url", "image_url": {"url": PNG}}],
        },
    ]
    list_ids = render(tokenizer, list_messages)
    assert list_ids.count(tokenizer.convert_tokens_to_ids(MEDIA_PAD)) == 1


def test_text_parts_render_like_plain_text(tokenizer):
    list_parts = [{"role": "user", "content": [{"type": "text", "text": "Hello there."}]}]
    list_plain = [{"role": "user", "content": "Hello there."}]
    assert render(tokenizer, list_parts) == render(tokenizer, list_plain)


def test_literal_placeholder_in_text_is_neutralized(tokenizer):
    list_messages = [{"role": "user", "content": "see <|kimi_image_placeholder|> here"}]
    list_ids = render(tokenizer, list_messages)
    assert list_ids.count(tokenizer.convert_tokens_to_ids(MEDIA_PAD)) == 0
