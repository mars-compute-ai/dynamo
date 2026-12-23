from typing import Any
from dynamo.llm.exceptions import InvalidArgument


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
    THINKING_OFF_TEMPERATURE_MIN = 0
    THINKING_OFF_TEMPERATURE_MAX = 1
    TOP_P_DEFAULT = 0.95
    MAX_TOKENS_DEFAULT = 131072
    LIST_CAP_KEYS = ("max_completion_tokens", "max_tokens")
    THINKING_OFF_TEMPERATURE_DEFAULT = 0.6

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
    def check_chat_sampling(cls, request: dict[str, Any]) -> None:
        """Refuse Chat sampling the vendor fixes (A3, MC-08).

        With thinking on, temperature is 1.0, top_p 0.95, n 1 and both penalties 0. With thinking
        off, temperature is in [0, 1] and the others as above. An omitted value, or one equal to
        the fixed value, passes.

        Args:
            request: the chat request

        Raises:
            InvalidArgument: a sampling parameter breaks the rule
        """
        is_off = cls.is_thinking_off(request)
        map_fixed = cls.MAP_THINKING_OFF_FIXED if is_off else cls.MAP_THINKING_FIXED
        mode = "with thinking off" if is_off else "with thinking on"
        for key, fixed in map_fixed.items():
            value = request.get(key)
            if value is None:
                continue
            if not (cls._is_number(value) and float(value) == float(fixed)):
                raise InvalidArgument(
                    f"'{key}' is fixed to {fixed} {mode} for this model, got {value!r}."
                )
        temperature = request.get("temperature")
        if (
            is_off
            and temperature is not None
            and not (
                cls._is_number(temperature)
                and cls.THINKING_OFF_TEMPERATURE_MIN
                <= temperature
                <= cls.THINKING_OFF_TEMPERATURE_MAX
            )
        ):
            raise InvalidArgument(
                f"'temperature' must be in [0, 1] with thinking off, got {temperature!r}."
            )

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

    @staticmethod
    def fit_output_cap(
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
            InvalidArgument: the prompt leaves no room, or the cap is above the window
        """
        room = window - num_prompt_tokens - 1
        if room < 1:
            raise InvalidArgument(
                f"This model's maximum input length is {window - 1} tokens. However, your "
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
        template_kwargs = cls.template_kwargs(request)
        for key in cls.LIST_EFFORT_KEYS:
            if template_kwargs.get(key) in cls.MAP_EFFORT_ALIAS:
                template_kwargs[key] = cls.MAP_EFFORT_ALIAS[template_kwargs[key]]
        if template_kwargs.get("thinking_effort") == cls.EFFORT_NONE:
            template_kwargs.pop("thinking_effort")
            template_kwargs["thinking"] = False
            template_kwargs["enable_thinking"] = False
            template_kwargs["thinking_mode"] = "disabled"
