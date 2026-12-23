from typing import Any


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

    def adapt(self, request: dict[str, Any]) -> None:
        """Apply the vendor API to a request in place.

        Args:
            request: the chat request
        """
        self.alias_effort(request)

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
