"""Write vectors.json: request bodies and the session id the K3 front's SessionKey.derive gives them.

Run with the front's sources on the path, e.g.
    PYTHONPATH=k3front-adm/front python3 make_vectors.py > vectors.json
"""

import json
import sys

from k3_front import PublicApi
from k3_session import SessionKey


class VectorWriter:
    """Builds the test vectors the Rust port of SessionKey.derive is checked against."""

    MAP_API_PATHS = {
        "chat": PublicApi.PATH_CHAT,
        "messages": PublicApi.PATH_MESSAGES,
        "responses": PublicApi.PATH_RESPONSES,
        "completions": PublicApi.PATH_COMPLETIONS,
    }
    PNG = "data:image/png;base64," + "iVBORw0KGgo" * 200
    MP4 = "data:video/mp4;base64," + "AAAAIGZ0eXBpc29t" * 100
    LONG_TEXT = "长文本 with ünïcode and \"quotes\"\n\t\\ " * 1000
    CONTROL_TEXT = "bell\u0007 nul-ish\u0001 del\u007f sep\u2028 emoji 😀 \b\f\r"

    @classmethod
    def list_cases(cls) -> list[tuple[str, str, dict | list | str]]:
        """The (name, api, body) cases."""
        user = {"role": "user", "content": "What is 17*23?"}
        system = {"role": "system", "content": "You are Kimi."}
        return [
            ("chat_user_only", "chat", {"messages": [user]}),
            ("chat_system_user", "chat", {"messages": [system, user]}),
            (
                "chat_later_turn",
                "chat",
                {"messages": [system, user, {"role": "assistant", "content": "391"}, {"role": "user", "content": "x2?"}]},
            ),
            ("chat_developer", "chat", {"messages": [{"role": "developer", "content": "dev"}, system, user]}),
            ("chat_assistant_first", "chat", {"messages": [{"role": "assistant", "content": "hi"}, user]}),
            ("chat_only_system", "chat", {"messages": [system]}),
            ("chat_non_dict_first", "chat", {"messages": ["text", user]}),
            (
                "chat_image",
                "chat",
                {"messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Describe."},
                    {"type": "image_url", "image_url": {"url": cls.PNG, "detail": "original"}},
                ]}]},
            ),
            (
                "chat_image_string_form",
                "chat",
                {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": cls.PNG}]}]},
            ),
            (
                "chat_video",
                "chat",
                {"messages": [{"role": "user", "content": [
                    {"type": "video_url", "video_url": {"url": cls.MP4}},
                    {"type": "text", "text": "What happens?"},
                ]}]},
            ),
            (
                "chat_unknown_part",
                "chat",
                {"messages": [{"role": "user", "content": [{"type": "thing", "b": 1, "a": {"x": 2}}, 7, None]}]},
            ),
            ("chat_long_text", "chat", {"messages": [{"role": "user", "content": cls.LONG_TEXT}]}),
            ("chat_control_chars", "chat", {"messages": [{"role": "user", "content": cls.CONTROL_TEXT}]}),
            ("chat_content_number", "chat", {"messages": [{"role": "user", "content": 3}]}),
            ("chat_content_object", "chat", {"messages": [{"role": "user", "content": {"type": "text", "text": "obj"}}]}),
            ("chat_role_missing", "chat", {"messages": [{"content": "no role"}]}),
            ("chat_empty", "chat", {"messages": []}),
            ("chat_no_messages", "chat", {"model": "kimi"}),
            ("chat_not_object", "chat", [1, 2]),
            (
                "messages_system_string",
                "messages",
                {"system": "Be brief.", "messages": [{"role": "user", "content": "hi"}]},
            ),
            (
                "messages_system_blocks_image",
                "messages",
                {
                    "system": [{"type": "text", "text": "Be brief."}],
                    "messages": [{"role": "user", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": cls.PNG[22:]}},
                        {"type": "text", "text": "what?"},
                    ]}],
                },
            ),
            ("messages_no_system", "messages", {"messages": [{"role": "user", "content": "hi"}]}),
            ("responses_string", "responses", {"instructions": "Be brief.", "input": "hi"}),
            (
                "responses_items",
                "responses",
                {"input": [
                    {"role": "developer", "content": "dev"},
                    {"role": "user", "content": [{"type": "input_text", "text": "hi"}, {"type": "input_image", "image_url": cls.PNG}]},
                    {"role": "assistant", "content": "x"},
                ]},
            ),
            ("responses_no_user", "responses", {"input": [{"type": "function_call_output", "call_id": "c", "output": "o"}]}),
            ("responses_empty", "responses", {"input": []}),
            ("completions_string", "completions", {"prompt": "Once upon a time"}),
            ("completions_batch", "completions", {"prompt": ["first", "second"]}),
            ("completions_tokens", "completions", {"prompt": list(range(20000))}),
            ("completions_token_batch", "completions", {"prompt": [[1, 2, 3], [4]]}),
            ("completions_empty", "completions", {"prompt": []}),
        ]

    @classmethod
    def write(cls) -> None:
        """Print the vectors as JSON."""
        list_out = []
        for name, api, body in cls.list_cases():
            list_out.append(
                {
                    "name": name,
                    "api": api,
                    "body": json.dumps(body, ensure_ascii=False),
                    "id": SessionKey.derive(cls.MAP_API_PATHS[api], body, None),
                },
            )
        json.dump(list_out, sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")


if __name__ == "__main__":
    VectorWriter.write()
