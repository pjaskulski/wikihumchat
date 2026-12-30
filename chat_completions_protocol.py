"""Adapter protokołu Chat Completions, w tym serwera GPU z LiteLLM."""

from errors import ChatError


def request_payload(messages, tools, settings, *, allow_tools, require_tools):
    payload = {
        "model": settings.model_name, "messages": messages,
        "temperature": settings.model_temperature,
        "max_tokens": settings.model_max_output_tokens, "stream": False,
    }
    if settings.model_send_chat_template_kwargs:
        payload["chat_template_kwargs"] = {"enable_thinking": settings.model_enable_thinking}
        if settings.model_enable_thinking and settings.model_reasoning_effort:
            payload["chat_template_kwargs"]["reasoning_effort"] = settings.model_reasoning_effort
    if allow_tools:
        payload["tools"] = tools
        payload["tool_choice"] = "required" if require_tools else "auto"
    return payload


def response_message(document):
    if not isinstance(document, dict) or not isinstance(document.get("choices"), list):
        raise ValueError
    choice = document["choices"][0]
    if not isinstance(choice, dict):
        raise ValueError
    if choice.get("finish_reason") not in {"stop", "tool_calls"}:
        raise ChatError(
            "model_incomplete",
            "Model nie ukończył odpowiedzi. Spróbuj zadać węższe pytanie.",
        )
    raw = choice["message"]
    if not isinstance(raw, dict) or raw.get("role") != "assistant":
        raise ValueError
    content = raw.get("content")
    calls = raw.get("tool_calls") or []
    if content is not None and not isinstance(content, str):
        raise ValueError
    if not isinstance(calls, list):
        raise ValueError
    if not calls and not (content or "").strip():
        raise ChatError(
            "model_empty_response", "Serwer modelu zwrócił pustą odpowiedź. Spróbuj ponownie.",
        )
    # Nie przekazuj dodatkowych pól ani ukrytego rozumowania do API.
    result = {"role": "assistant", "content": content}
    if calls:
        result["tool_calls"] = calls
    return result
