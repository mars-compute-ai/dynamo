import json
import math
import os
import re
import secrets
from typing import Any
from dynamo.llm.exceptions import InvalidArgument

from .sglang_kimi_k3_schema import ToolSchema


class KimiK3Request:
    """Kimi-K3.1-Pro's vendor API applied to a chat request before its prompt is rendered.

    The request is the chat dict the HTTP layer hands the SGLang chat processor, whichever public
    protocol it came in on; every rule changes it in place or refuses it.
    """

    LIST_TEMPLATE_KWARGS_KEYS = ("chat_template_kwargs", "chat_template_args")
    LIST_EFFORT_KEYS = ("reasoning_effort", "thinking_effort")
    MAP_EFFORT_ALIAS = {
        "minimal": "low",
        "medium": "high",
        "xhigh": "max",
    }
    EFFORT_NONE = "none"
    PROTOCOL_METADATA_KEY = "dynamo.protocol"
    PROTOCOL_CHAT = "chat"
    PROTOCOL_MESSAGES = "messages"
    PROTOCOL_RESPONSES = "responses"
    MAP_THINKING_FIXED = {
        "temperature": 1.0,
        "top_p": 0.95,
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
    }
    MAP_THINKING_OFF_FIXED = {
        "top_p": 0.95,
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
    }
    # The HTTP layer parses sampling values as 32-bit floats (0.95 arrives as 0.949999988...)
    FIXED_VALUE_REL_TOL = 1e-6
    # the customer contract's input limit, as the front enforced it (INPUT_TOKENS_MAX)
    INPUT_TOKENS_MAX = 1048570
    THINKING_OFF_TEMPERATURE_MIN = 0
    THINKING_OFF_TEMPERATURE_MAX = 1
    TOP_P_DEFAULT = 0.95
    TOOL_CALL_ID_HEX_BYTES = 4
    MAP_THINKING_OFF_KWARGS = {
        "thinking": False,
        "enable_thinking": False,
        "thinking_mode": "disabled",
    }
    TOOL_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,127}$")
    TOOL_NAME_RULE = (
        "must start with a letter and contain only letters, digits, '_' or '-' "
        "(at most 128 characters)"
    )
    MAX_TOKENS_DEFAULT = 131072
    LIST_CAP_KEYS = ("max_completion_tokens", "max_tokens")
    THINKING_OFF_TEMPERATURE_DEFAULT = 0.6
    # kvv (default): with thinking on, any temperature in [0, 1] passes and sampling uses 1.0;
    # mc08: with thinking on, temperature must be 1.0 (the old front's K3_SAMPLING_MODE)
    SAMPLING_MODE_ENV = "K3_SAMPLING_MODE"
    SAMPLING_MODE_MC08 = "mc08"

    def adapt(
        self,
        request: dict[str, Any],
        protocol: str = PROTOCOL_CHAT,
    ) -> None:
        """Apply the vendor API to a request in place.

        Args:
            request: the chat request
            protocol: the public protocol it came in on, one of the PROTOCOL_* values

        Raises:
            InvalidArgument: the vendor API refuses the request
        """
        self.alias_effort(request)
        self.continue_partial_assistant(request)
        self.check_tools(request)
        self.canonicalize_schemas(request)
        if protocol == self.PROTOCOL_CHAT:
            self.check_chat_sampling(request)
        self.fill_sampling_defaults(request)
        self.fill_output_cap(request)

    @classmethod
    def protocol_of(cls, context: Any) -> str:  # noqa: ANN401 -- the runtime's request context
        """The public protocol a request came in on, as the HTTP layer records it.

        The HTTP layer converts Messages and Responses requests into chat requests and names the
        original protocol in the request context's metadata; a request without it is Chat.

        Args:
            context: the request context, or None

        Returns:
            one of the PROTOCOL_* values
        """
        metadata = getattr(context, "metadata", None)
        if metadata is None:
            return cls.PROTOCOL_CHAT
        return metadata.get(cls.PROTOCOL_METADATA_KEY, cls.PROTOCOL_CHAT) or cls.PROTOCOL_CHAT

    @classmethod
    def is_thinking_off(cls, request: dict[str, Any]) -> bool:
        """Whether a request turns thinking off, in any spelling the HTTP layer leaves.

        Args:
            request: the chat request

        Returns:
            True when thinking is off
        """
        if request.get("reasoning_effort") == cls.EFFORT_NONE:
            return True
        for key in cls.LIST_TEMPLATE_KWARGS_KEYS:
            template_kwargs = request.get(key)
            if not isinstance(template_kwargs, dict):
                continue
            if (
                template_kwargs.get("thinking") is False
                or template_kwargs.get("enable_thinking") is False
                or template_kwargs.get("thinking_mode") == "disabled"
                or template_kwargs.get("reasoning_effort") == cls.EFFORT_NONE
            ):
                return True
        return False

    @classmethod
    def continue_partial_assistant(cls, request: dict[str, Any]) -> None:
        """Continue a last assistant message marked partial, in the response channel (MC-31).

        The request is marked continue_final_message and thinking is turned off, so the prompt
        ends in the open response channel followed by the partial text.

        Args:
            request: the chat request, changed in place
        """
        list_messages = request.get("messages")
        if not (
            isinstance(list_messages, list)
            and list_messages
            and isinstance(list_messages[-1], dict)
            and list_messages[-1].get("role") == "assistant"
            and list_messages[-1].get("partial") is True
        ):
            return
        request["continue_final_message"] = True
        request.pop("reasoning_effort", None)
        cls.template_kwargs(request).update(cls.MAP_THINKING_OFF_KWARGS)

    @classmethod
    def check_tools(cls, request: dict[str, Any]) -> None:
        """Refuse tool declarations the vendor API refuses (MC-11, MC-13, MC-14).

        Tool names have the vendor's form and are unique across `tools` and every system
        message's tools. Only a system message with empty content may declare tools.

        Args:
            request: the chat request

        Raises:
            InvalidArgument: a tool name or a tool-declaring message breaks the rule
        """
        list_names = cls._tool_names(request.get("tools"), "tools")
        for message_index, message in enumerate(request.get("messages") or []):
            if not isinstance(message, dict) or not message.get("tools"):
                continue
            if message.get("role") != "system":
                raise InvalidArgument(
                    f"messages[{message_index}]: tools may only be declared in a system message "
                    f"(got role {message.get('role')!r})."
                )
            if message.get("content") not in (None, "", []):
                raise InvalidArgument(
                    f"messages[{message_index}]: a system message that declares tools must "
                    "have empty content."
                )
            list_names += cls._tool_names(message["tools"], f"messages[{message_index}].tools")
        list_duplicates = sorted({name for name in list_names if list_names.count(name) > 1})
        if list_duplicates:
            raise InvalidArgument(
                f"Duplicate tool name(s): {', '.join(list_duplicates)}. Tool names must be unique "
                "across 'tools' and every system message's tools."
            )

    @classmethod
    def canonicalize_schemas(cls, request: dict[str, Any]) -> None:
        """Canonicalise tool and response_format schemas as the vendor does (MC-17/18/19/23).

        Tool parameters in `tools` and in system messages are canonicalised, refused when no
        finite value satisfies them, and relieved of length bounds the output cap cannot reach;
        response_format's JSON schema is canonicalised.

        Args:
            request: the chat request, changed in place

        Raises:
            InvalidArgument: a tool's parameters admit no finite value
        """
        list_tool_sets = [("tools", request.get("tools"))] + [
            (f"messages[{message_index}].tools", message.get("tools"))
            for message_index, message in enumerate(request.get("messages") or [])
            if isinstance(message, dict)
        ]
        cap = next(
            (request[key] for key in cls.LIST_CAP_KEYS if request.get(key) is not None),
            None,
        )
        for where, list_tools in list_tool_sets:
            ToolSchema.canonicalize_tools(list_tools, where)
            for tool in list_tools if isinstance(list_tools, list) else []:
                function = tool.get("function") if isinstance(tool, dict) else None
                if isinstance(function, dict) and isinstance(function.get("parameters"), dict):
                    ToolSchema.drop_unreachable_bounds(function["parameters"], cap)
        ToolSchema.canonicalize_response_format(request.get("response_format"))

    @classmethod
    def _tool_names(cls, list_tools: Any, where: str) -> list[str]:  # noqa: ANN401
        """The function names of a tools array, each checked against the vendor's form."""
        list_names: list[str] = []
        for tool_index, tool in enumerate(list_tools if isinstance(list_tools, list) else []):
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict) or "name" not in function:
                continue
            name = function["name"]
            if not (isinstance(name, str) and cls.TOOL_NAME_PATTERN.match(name)):
                raise InvalidArgument(
                    f"'{where}[{tool_index}].function.name' {cls.TOOL_NAME_RULE}, got {name!r}."
                )
            list_names.append(name)
        return list_names

    @classmethod
    def tool_call_id(
        cls,
        name: str,
        index: int,
    ) -> str:
        """A Kimi tool-call id: function name, index across the conversation, 8 hex digits (MC-27).

        Args:
            name: the function name
            index: the call's index across the conversation (history calls plus this answer's)

        Returns:
            the id, e.g. get_weather_2_1a2b3c4d
        """
        return f"{name}_{index}_{secrets.token_hex(cls.TOOL_CALL_ID_HEX_BYTES)}"

    @staticmethod
    def drop_reasoning(choice: dict[str, Any] | None) -> None:
        """Drop the reasoning of a thinking-off answer's chat choice, in place.

        The model may still reason with thinking off; the vendor returns none of it.

        Args:
            choice: a streamed chat choice, or None
        """
        delta = (choice or {}).get("delta")
        if isinstance(delta, dict):
            delta.pop("reasoning_content", None)
            delta.pop("reasoning", None)

    @classmethod
    def check_chat_sampling(cls, request: dict[str, Any]) -> None:
        """Refuse Chat sampling the vendor fixes (A3, MC-08).

        top_p is 0.95, n 1 and both penalties 0. Temperature is in [0, 1]; with thinking on it
        samples at 1.0, or with K3_SAMPLING_MODE=mc08 it must be 1.0. An omitted value, or one
        equal to the fixed value, passes.

        Args:
            request: the chat request

        Raises:
            InvalidArgument: a sampling parameter breaks the rule
        """
        is_off = cls.is_thinking_off(request)
        map_fixed = cls.MAP_THINKING_OFF_FIXED if is_off else cls.MAP_THINKING_FIXED
        mode = "with thinking off" if is_off else "with thinking on"
        is_temperature_ranged = is_off or not cls.is_sampling_mode_mc08()
        if is_temperature_ranged:
            map_fixed = {key: value for key, value in map_fixed.items() if key != "temperature"}
        for key, fixed in map_fixed.items():
            value = request.get(key)
            if value is None:
                continue
            if not (
                cls._is_number(value)
                and math.isclose(
                    float(value),
                    float(fixed),
                    rel_tol=cls.FIXED_VALUE_REL_TOL,
                )
            ):
                raise InvalidArgument(
                    f"'{key}' is fixed to {fixed} {mode} for this model, got {value!r}."
                )
        temperature = request.get("temperature")
        if temperature is None or not is_temperature_ranged:
            return
        if not (
            cls._is_number(temperature)
            and cls.THINKING_OFF_TEMPERATURE_MIN <= temperature <= cls.THINKING_OFF_TEMPERATURE_MAX
        ):
            raise InvalidArgument(f"'temperature' must be in [0, 1] {mode}, got {temperature!r}.")
        if not is_off:
            request["temperature"] = cls.MAP_THINKING_FIXED["temperature"]

    @classmethod
    def is_sampling_mode_mc08(cls) -> bool:
        """Whether K3_SAMPLING_MODE asks for the strict MC-08 rule (thinking temperature 1.0).

        Returns:
            True when K3_SAMPLING_MODE is mc08
        """
        return os.environ.get(cls.SAMPLING_MODE_ENV, "").strip().lower() == cls.SAMPLING_MODE_MC08

    @classmethod
    def fill_sampling_defaults(cls, request: dict[str, Any]) -> None:
        """Fill the vendor's sampling defaults where the request states none (A3).

        top_p is 0.95, and with thinking off temperature is 0.6.

        Args:
            request: the chat request, changed in place
        """
        if request.get("top_p") is None:
            request["top_p"] = cls.TOP_P_DEFAULT
        if request.get("temperature") is None and cls.is_thinking_off(request):
            request["temperature"] = cls.THINKING_OFF_TEMPERATURE_DEFAULT

    @classmethod
    def fill_output_cap(cls, request: dict[str, Any]) -> None:
        """Cap the output at the vendor's default where the request states no cap (A4).

        Args:
            request: the chat request, changed in place
        """
        if all(request.get(key) is None for key in cls.LIST_CAP_KEYS):
            request["max_tokens"] = cls.MAX_TOKENS_DEFAULT

    @classmethod
    def fit_output_cap(
        cls,
        num_prompt_tokens: int,
        max_tokens: int | None,
        window: int,
    ) -> int | None:
        """The output cap lowered to the room the context window leaves (MC-40, 4.27).

        A cap that fits is kept. One that does not is lowered to the window less the prompt and
        one token, as the vendor answers instead of refusing. A cap above the window itself
        (4.28), or a prompt that leaves no room, is refused as the engine refuses it.

        Args:
            num_prompt_tokens: the rendered prompt's tokens
            max_tokens: the output cap, or None for none
            window: the model's context window

        Returns:
            the cap to generate with

        Raises:
            InvalidArgument: the prompt is past the input limit or leaves no room, or the cap is above
                the window
        """
        room = window - num_prompt_tokens - 1
        limit = min(cls.INPUT_TOKENS_MAX, window - 2)
        if num_prompt_tokens > limit:
            raise InvalidArgument(
                f"This model's maximum input length is {limit} tokens. However, your "
                f"messages resulted in {num_prompt_tokens} tokens. Please reduce the length of "
                "the messages."
            )
        if max_tokens is None or max_tokens <= room:
            return max_tokens
        if max_tokens > window:
            raise InvalidArgument(
                "Requested token count exceeds the model's maximum context length of "
                f"{window} tokens. You requested a total of {num_prompt_tokens + max_tokens} "
                f"tokens: {num_prompt_tokens} tokens from the input messages and {max_tokens} "
                "tokens for the completion. Please reduce the number of tokens in the input "
                "messages or the completion to fit within the limit."
            )
        return room

    @staticmethod
    def _is_number(value: Any) -> bool:  # noqa: ANN401 -- any parsed JSON
        """Whether a JSON value is a number."""
        return isinstance(value, int | float) and not isinstance(value, bool)

    @classmethod
    def template_kwargs(cls, request: dict[str, Any]) -> dict[str, Any]:
        """The request's chat template arguments, attached to it when it had none.

        Args:
            request: the chat request

        Returns:
            the arguments the prompt renderer reads
        """
        for key in cls.LIST_TEMPLATE_KWARGS_KEYS:
            if isinstance(request.get(key), dict):
                return request[key]
        request[cls.LIST_TEMPLATE_KWARGS_KEYS[0]] = {}
        return request[cls.LIST_TEMPLATE_KWARGS_KEYS[0]]

    @classmethod
    def alias_effort(cls, request: dict[str, Any]) -> None:
        """Rewrite the vendor's effort aliases to the tiers K3.1's encoder renders (A2).

        minimal becomes low, medium high and xhigh max, wherever the effort is stated. A template
        thinking_effort of none turns thinking off, as reasoning_effort none already does.

        Args:
            request: the chat request, changed in place
        """
        if request.get("reasoning_effort") in cls.MAP_EFFORT_ALIAS:
            request["reasoning_effort"] = cls.MAP_EFFORT_ALIAS[request["reasoning_effort"]]
        for kwargs_key in cls.LIST_TEMPLATE_KWARGS_KEYS:
            template_kwargs = request.get(kwargs_key)
            if not isinstance(template_kwargs, dict):
                continue
            for key in cls.LIST_EFFORT_KEYS:
                if template_kwargs.get(key) in cls.MAP_EFFORT_ALIAS:
                    template_kwargs[key] = cls.MAP_EFFORT_ALIAS[template_kwargs[key]]
            if template_kwargs.get("thinking_effort") == cls.EFFORT_NONE:
                template_kwargs.pop("thinking_effort")
                template_kwargs.update(cls.MAP_THINKING_OFF_KWARGS)


class KimiK3Usage:
    """Prompt tokens as Kimi-K3.1-Pro's vendor API bills them (T2, R2, KVV prompt_tokens).

    The vendor leaves out of usage the 3-token assistant generation stub that opens the answer,
    and the 6-token empty think block a thinking-off prompt carries (T1). Cached tokens never
    exceed the prompt so reported.

    Attributes:
        num_unbilled: the prompt's tokens usage leaves out
    """

    LIST_THINKING_OFF_TAIL = (163587, 39964, 163589, 163588, 39964, 163589, 163587, 12092, 163589)
    NUM_EMPTY_THINK_TOKENS = 6
    LIST_RESPONSE_STUB = (163587, 12092, 163589)
    LIST_THINK_STUB = (163587, 39964, 163589)
    LIST_STUBS = (LIST_RESPONSE_STUB, LIST_THINK_STUB)
    LIST_DETAIL_KEYS = ("cached_tokens", "cache_write_tokens")
    PROMPT_TOKENS_HEADER = "x-msh-usage-prompt-tokens"
    CACHED_TOKENS_HEADER = "x-msh-usage-cached-tokens"

    def __init__(self, list_prompt_ids: list[int]) -> None:
        self.num_prompt = len(list_prompt_ids)
        self.num_unbilled = self.unbilled_tokens(list_prompt_ids)
        self.num_reasoning = 0
        self._think_gate = KimiK3AnswerGate(list_prompt_ids)

    def add_generated(self, list_token_ids: list[int]) -> None:
        """Count the generated tokens that are thinking: those up to the think channel's close.

        Args:
            list_token_ids: the tokens generated next
        """
        if self._think_gate.is_open:
            return
        split = self._think_gate.find_open(list_token_ids)
        self.num_reasoning += len(list_token_ids) if split is None else split

    @classmethod
    def unbilled_tokens(cls, list_prompt_ids: list[int]) -> int:
        """The tokens of a rendered prompt that usage leaves out.

        Args:
            list_prompt_ids: the prompt as sent to the engine

        Returns:
            the empty think block's and the generation stub's tokens, when present
        """
        num_tail = len(cls.LIST_THINKING_OFF_TAIL)
        if tuple(list_prompt_ids[-num_tail:]) == cls.LIST_THINKING_OFF_TAIL:
            return cls.NUM_EMPTY_THINK_TOKENS + len(cls.LIST_STUBS[0])
        for stub in cls.LIST_STUBS:
            if tuple(list_prompt_ids[-len(stub) :]) == stub:
                return len(stub)
        return 0

    def bill(self, usage: dict[str, Any]) -> dict[str, Any]:
        """A Chat usage object with the prompt as the vendor bills it.

        Cached and cache-written prompt tokens are always stated, 0 when none (2.01), and so are
        the reasoning tokens counted by add_generated (stream spec P0.1).

        Args:
            usage: the usage the engine's counts give; it is not changed

        Returns:
            the billed usage
        """
        billed = dict(usage)
        prompt_tokens = usage.get("prompt_tokens")
        if isinstance(prompt_tokens, int) and self.num_unbilled:
            billed["prompt_tokens"] = max(0, prompt_tokens - self.num_unbilled)
            billed["total_tokens"] = billed["prompt_tokens"] + (usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details")
        details = dict(details) if isinstance(details, dict) else {}
        for key in self.LIST_DETAIL_KEYS:
            if not isinstance(details.get(key), int):
                details[key] = 0
        if isinstance(billed.get("prompt_tokens"), int):
            details["cached_tokens"] = min(details["cached_tokens"], billed["prompt_tokens"])
        billed["prompt_tokens_details"] = details
        completion_details = usage.get("completion_tokens_details")
        completion_details = (
            dict(completion_details) if isinstance(completion_details, dict) else {}
        )
        if not isinstance(completion_details.get("reasoning_tokens"), int):
            completion_details["reasoning_tokens"] = self.num_reasoning
        billed["completion_tokens_details"] = completion_details
        return billed

    def set_headers(
        self,
        context: Any,  # noqa: ANN401 -- the runtime's request context
        usage: dict[str, Any],
    ) -> bool:
        """State the billed prompt and cached tokens in the vendor's usage headers (MC-25).

        Args:
            context: the request context, or None
            usage: the usage the engine has reported so far, possibly empty

        Returns:
            True when the response carries the headers; False when it cannot, as once committed
        """
        if context is None or not hasattr(context, "set_response_header"):
            return False
        billed = self.bill(dict(usage, prompt_tokens=usage.get("prompt_tokens", self.num_prompt)))
        map_headers = {
            self.PROMPT_TOKENS_HEADER: billed["prompt_tokens"],
            self.CACHED_TOKENS_HEADER: billed["prompt_tokens_details"]["cached_tokens"],
        }
        return all(
            context.set_response_header(name, str(value)) for name, value in map_headers.items()
        )


class KimiK3AnswerGate:
    """Where a Kimi-K3 answer starts in the generated tokens, for stop strings (M2).

    The vendor matches stop strings against the answer only, never against thinking. The gate
    opens after the token sequence that closes the think channel; with no think channel open in
    the prompt it is open from the start.

    Attributes:
        is_open: whether the answer has started
    """

    LIST_THINK_END = (163588, 39964, 163589)

    def __init__(self, list_prompt_ids: list[int]) -> None:
        num_stub = len(KimiK3Usage.LIST_THINK_STUB)
        self.is_open = tuple(list_prompt_ids[-num_stub:]) != KimiK3Usage.LIST_THINK_STUB
        self._list_tail: list[int] = []

    def find_open(self, list_token_ids: list[int]) -> int | None:
        """Find where the answer starts in the next generated tokens, and open the gate there.

        Args:
            list_token_ids: the tokens generated next

        Returns:
            the index in list_token_ids just past the think channel's end, or None when the
            think channel does not end in them
        """
        num_end = len(self.LIST_THINK_END)
        list_ids = self._list_tail + list_token_ids
        for start in range(len(list_ids) - num_end + 1):
            if tuple(list_ids[start : start + num_end]) == self.LIST_THINK_END:
                self.is_open = True
                return start + num_end - len(self._list_tail)
        self._list_tail = list_ids[-(num_end - 1) :]
        return None


class KimiK3InternalContent:
    """The generated tokens behind each streamed Chat frame, as the vendor sends them (P0.5, MC-24).

    Asked for with stream_options.include_internal_content on a streamed Chat request. Every
    generated token goes out once and in order, with its sampled logprob, on the next frame that
    is sent; the first part opens with the channel the prompt opened (think or response), scored
    MISSING_LOGPROB. A frame with no new tokens carries none.
    """

    MISSING_LOGPROB = -9999.0

    def __init__(self, list_prompt_ids: list[int]) -> None:
        num_stub = len(KimiK3Usage.LIST_THINK_STUB)
        is_thinking = tuple(list_prompt_ids[-num_stub:]) == KimiK3Usage.LIST_THINK_STUB
        list_start = KimiK3Usage.LIST_THINK_STUB if is_thinking else KimiK3Usage.LIST_RESPONSE_STUB
        self._list_ids: list[int] = list(list_start)
        self._list_logprobs: list[float] = [self.MISSING_LOGPROB] * len(list_start)

    @staticmethod
    def is_requested(request: dict[str, Any]) -> bool:
        """Whether a request asks for internal content.

        Args:
            request: the chat request

        Returns:
            True for a streamed request with stream_options.include_internal_content true
        """
        stream_options = request.get("stream_options")
        return bool(
            request.get("stream")
            and isinstance(stream_options, dict)
            and stream_options.get("include_internal_content") is True
        )

    def add(
        self,
        list_token_ids: list[int],
        list_logprobs: list[float] | None,
    ) -> None:
        """Queue generated tokens for the next frame.

        Args:
            list_token_ids: the tokens, in generation order
            list_logprobs: their sampled logprobs, or None when the engine sent none
        """
        if not isinstance(list_logprobs, list) or len(list_logprobs) != len(list_token_ids):
            list_logprobs = [self.MISSING_LOGPROB] * len(list_token_ids)
        self._list_ids.extend(list_token_ids)
        self._list_logprobs.extend(
            self.MISSING_LOGPROB if logprob is None else logprob for logprob in list_logprobs
        )

    def take(self) -> list[dict[str, Any]] | None:
        """The internal content of the frame being sent: the tokens queued since the last one.

        Returns:
            one part with the tokens and their logprobs, or None when none are queued
        """
        if not self._list_ids:
            return None
        list_parts = [{"token_ids": self._list_ids, "logprobs": self._list_logprobs}]
        self._list_ids = []
        self._list_logprobs = []
        return list_parts


class KimiK3StreamFrames:
    """A streamed Kimi-K3 Chat answer in the vendor's frames (stream spec §5, §7, §8, P0.4).

    Each chunk the processor makes is sent as frames of one kind each: a role-only first frame
    (`content` "", no logprobs), then increments that carry one of reasoning_content, content or
    tool_calls, with a `reasoning_content` "" frame between the thinking and what follows it
    (a tool call's first frame has its id, type, name and empty arguments, which follow
    in their own frames), then an end frame with an empty delta, the finish_reason and the
    choice's usage. Top-level usage goes only on a final `choices=[]` frame, sent when the
    request sets stream_options.include_usage. With internal content asked for, the role frame
    carries the channel opening and a chunk's tokens are shared among its frames (see
    _place_internal).

    Attributes:
        usage: the request's billed usage, for an end frame whose chunk states none
        include_usage: the client asked for the summary frame
        is_internal: the client asked for internal content
    """

    LIST_BASE_KEYS = ("id", "created", "model", "object")
    LIST_SPLIT_KEYS = ("choices", "usage", "llm_metrics")
    METRICS_CHUNK_KEY = "chunk_tokens"

    def __init__(self, usage: KimiK3Usage, include_usage: bool, is_internal: bool) -> None:
        self.usage = usage
        self.include_usage = include_usage
        self.is_internal = is_internal
        self._is_started = False
        self._is_finished = False
        self._is_thinking = False
        self._list_held_ids: list[int] = []
        self._list_held_logprobs: list[float] = []

    @staticmethod
    def applies(request: dict[str, Any], protocol: str) -> bool:
        """Whether a K3 request's answer is sent in these frames.

        Args:
            request: the chat request
            protocol: the public protocol it came in on

        Returns:
            True for a streamed Chat Completions request
        """
        return protocol == KimiK3Request.PROTOCOL_CHAT and bool(request.get("stream"))

    @staticmethod
    def engine_request(request: dict[str, Any]) -> dict[str, Any]:
        """The request as the processor sees it: its last chunk always states usage, once.

        Args:
            request: the chat request; it is not changed

        Returns:
            a shallow copy whose stream options ask for usage at the end only
        """
        options = request.get("stream_options")
        options = dict(options) if isinstance(options, dict) else {}
        options.update(include_usage=True, continuous_usage_stats=False)
        return dict(request, stream_options=options)

    def envelopes(self, envelope: dict[str, Any]) -> list[dict[str, Any]]:
        """The envelopes to send for one envelope the processor yielded.

        Args:
            envelope: an annotated envelope; one without a single-choice chunk passes as it is

        Returns:
            the envelopes of its frames, in order
        """
        data = envelope.get("data")
        if not isinstance(data, dict) or len(data.get("choices") or []) != 1:
            return [envelope]
        if self._is_finished:
            return []
        base = {key: data[key] for key in self.LIST_BASE_KEYS if key in data}
        list_choices = self.choices(data["choices"][0], data.get("usage"), data.get("llm_metrics"))
        list_frames = [dict(base, choices=[choice]) for choice in list_choices]
        metrics = data.get("llm_metrics")
        if not list_frames:
            if metrics is None:
                return []
            return [
                {
                    "_dynamo_annotated": True,
                    "event": "llm_metrics",
                    "comment": [json.dumps(metrics)],
                }
            ]
        if metrics is not None:
            list_frames[0]["llm_metrics"] = metrics
            for frame in list_frames[1:]:
                frame["llm_metrics"] = dict(metrics, **{self.METRICS_CHUNK_KEY: 0})
        list_frames[-1].update(
            (key, value) for key, value in data.items() if key not in self.LIST_SPLIT_KEYS
        )
        if self._is_finished and self.include_usage:
            summary = dict(base, choices=[], usage=list_choices[-1]["usage"])
            if metrics is not None:
                summary["llm_metrics"] = dict(metrics, **{self.METRICS_CHUNK_KEY: 0})
            list_frames.append(summary)
        return [dict(envelope, data=frame) for frame in list_frames]

    def choices(
        self,
        choice: dict[str, Any],
        usage: dict[str, Any] | None,
        metrics: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """The frames' choices for one choice the processor made.

        Args:
            choice: the choice; it is not changed
            usage: the chunk's billed usage, if it states one
            metrics: the chunk's llm_metrics, for the token counts when usage is missing

        Returns:
            the choices of the frames to send, in order
        """
        index = choice.get("index", 0)
        list_out: list[dict[str, Any]] = []
        if not self._is_started:
            self._is_started = True
            list_out.append(self._frame(index, {"role": "assistant", "content": ""}))
        num_role = len(list_out)
        delta = choice.get("delta") or {}
        logprobs = choice.get("logprobs")
        if isinstance(delta.get("reasoning_content"), str):
            list_out.append(self._frame(index, {"reasoning_content": delta["reasoning_content"]}))
            self._is_thinking = bool(delta["reasoning_content"])
        if self._is_thinking and (delta.get("content") or delta.get("tool_calls")):
            list_out.append(self._frame(index, {"reasoning_content": ""}))
            self._is_thinking = False
        if delta.get("content"):
            list_out.append(self._frame(index, {"content": delta["content"]}))
        for tool_call in delta.get("tool_calls") or []:
            list_out.extend(self._tool_call_frames(index, tool_call))
        finish_reason = choice.get("finish_reason")
        if logprobs and len(list_out) == num_role and finish_reason is None:
            list_out.append(self._frame(index, {"content": ""}))
        if logprobs:
            target = list_out[num_role] if len(list_out) > num_role else None
            if target is not None:
                target["logprobs"] = logprobs
        if finish_reason is not None:
            end = self._frame(index, {}, finish_reason=finish_reason)
            if logprobs and len(list_out) == num_role:
                end["logprobs"] = logprobs
            end["usage"] = usage if isinstance(usage, dict) else self._usage_of(metrics)
            list_out.append(end)
            self._is_finished = True
        if self.is_internal:
            self._place_internal(list_out, num_role, choice.get("internal_content") or [])
        return list_out

    def _place_internal(
        self,
        list_out: list[dict[str, Any]],
        num_role: int,
        list_parts: list[dict[str, Any]],
    ) -> None:
        """Share a chunk's internal content among its frames, each part with at least one token.

        The role frame takes the channel opening; of the rest, each frame after the first takes
        one token from the end, in order, and the first takes the others. A frame left with no
        token carries no internal_content (stream spec P0.5: token_ids is never empty). Tokens of
        a chunk that makes no frame wait for the next one.
        """
        list_ids = self._list_held_ids + [
            token_id for part in list_parts for token_id in part.get("token_ids") or []
        ]
        list_logprobs = self._list_held_logprobs + [
            logprob for part in list_parts for logprob in part.get("logprobs") or []
        ]
        self._list_held_ids, self._list_held_logprobs = [], []
        num_stub = len(KimiK3Usage.LIST_THINK_STUB)
        if num_role and tuple(list_ids[:num_stub]) in KimiK3Usage.LIST_STUBS:
            list_out[0]["internal_content"] = [
                {"token_ids": list_ids[:num_stub], "logprobs": list_logprobs[:num_stub]}
            ]
            list_ids, list_logprobs = list_ids[num_stub:], list_logprobs[num_stub:]
        list_rest = list_out[num_role:]
        if not list_ids:
            return
        if not list_rest:
            if not list_out:
                self._list_held_ids, self._list_held_logprobs = list_ids, list_logprobs
                return
            list_parts_role = list_out[0].setdefault(
                "internal_content",
                [{"token_ids": [], "logprobs": []}],
            )
            list_parts_role[0]["token_ids"] = list_parts_role[0]["token_ids"] + list_ids
            list_parts_role[0]["logprobs"] = list_parts_role[0]["logprobs"] + list_logprobs
            return
        num_tail = min(len(list_rest) - 1, len(list_ids) - 1)
        num_head = len(list_ids) - num_tail
        list_rest[0]["internal_content"] = [
            {"token_ids": list_ids[:num_head], "logprobs": list_logprobs[:num_head]}
        ]
        for offset in range(num_tail):
            position = num_head + offset
            list_rest[1 + offset]["internal_content"] = [
                {
                    "token_ids": list_ids[position : position + 1],
                    "logprobs": list_logprobs[position : position + 1],
                }
            ]

    @staticmethod
    def _frame(
        index: int,
        delta: dict[str, Any],
        finish_reason: str | None = None,
    ) -> dict[str, Any]:
        return {"index": index, "delta": delta, "finish_reason": finish_reason, "logprobs": None}

    def _tool_call_frames(self, index: int, tool_call: dict[str, Any]) -> list[dict[str, Any]]:
        """A tool call delta as a header frame (empty arguments) and an arguments frame."""
        function = tool_call.get("function") or {}
        arguments = function.get("arguments") or ""
        list_frames = []
        if tool_call.get("id") or function.get("name"):
            header = {
                "index": tool_call.get("index", 0),
                "id": tool_call.get("id"),
                "type": tool_call.get("type") or "function",
                "function": {"name": function.get("name"), "arguments": ""},
            }
            list_frames.append(self._frame(index, {"tool_calls": [header]}))
        if arguments:
            piece = {"index": tool_call.get("index", 0), "function": {"arguments": arguments}}
            list_frames.append(self._frame(index, {"tool_calls": [piece]}))
        return list_frames

    def _usage_of(self, metrics: dict[str, Any] | None) -> dict[str, Any]:
        """Billed usage from a chunk's llm_metrics, for an end frame whose chunk states none."""
        metrics = metrics or {}
        prompt_tokens = metrics.get("input_tokens", self.usage.num_prompt)
        completion_tokens = metrics.get("output_tokens", 0)
        return self.usage.bill(
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": metrics.get("cached_tokens", 0),
                },
            }
        )
