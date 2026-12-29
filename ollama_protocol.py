"""Adapter natywnego Ollama Cloud do wewnętrznego protokołu narzędzi."""

import json
from uuid import uuid4

from errors import ChatError


OLLAMA_CHAT_URL = "https://ollama.com/api/chat"


def request_payload(messages, tools, settings, *, allow_tools, require_tools):
    """Kopiuj wiadomości; wyniki wiąż przez tool_name zamiast tool_call_id."""
    converted = []
    tool_names = {}
    for message in messages:
        item = {"role": message["role"], "content": message.get("content") or ""}
        if message["role"] == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError
                tool_names[call["id"]] = function["name"]
                calls.append({"type": "function", "function": {
                    "name": function["name"], "arguments": arguments,
                }})
            item["tool_calls"] = calls
        if message["role"] == "tool":
            item["tool_name"] = tool_names[message["tool_call_id"]]
        converted.append(item)
    if allow_tools and tools and require_tools:
        # Natywne API nie udostępnia tool_choice=required. Kontrola odpowiedzi
        # i wymóg wykonania kwerendy nadal obowiązują w check_scope/ChatService.
        instruction = "\nIn this step, call an available function tool; do not answer without a tool call."
        if converted and converted[0]["role"] == "system":
            converted[0]["content"] += instruction
        else:
            converted.insert(0, {"role": "system", "content": instruction.strip()})
    payload = {
        "model": settings.ollama_model,
        "messages": converted,
        "stream": False,
        "think": settings.ollama_think_value,
        "options": {"temperature": settings.model_temperature,
                    "num_predict": settings.model_max_output_tokens},
    }
    if allow_tools and tools:
        payload["tools"] = tools
    return payload


def response_message(document):
    if not isinstance(document, dict):
        raise ValueError
    if document.get("error"):
        raise ChatError("model_server_error", "Serwer modelu zwrócił błąd. Spróbuj ponownie.")
    if document.get("done") is not True or document.get("done_reason") not in {None, "stop", "tool_calls"}:
        raise ChatError("model_incomplete", "Model nie ukończył odpowiedzi. Spróbuj zadać węższe pytanie.")
    raw = document["message"]
    if not isinstance(raw, dict) or raw.get("role") != "assistant":
        raise ValueError
    content = raw.get("content")
    calls = raw.get("tool_calls") or []
    if content is not None and not isinstance(content, str) or not isinstance(calls, list):
        raise ValueError
    if not calls and not (content or "").strip():
        raise ChatError("model_empty_response", "Serwer modelu zwrócił pustą odpowiedź. Spróbuj ponownie.")
    result = {"role": "assistant", "content": content}
    if calls:
        normalized = []
        for call in calls:
            function = call["function"]
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise ValueError
            arguments = function.get("arguments")
            if isinstance(arguments, dict):
                arguments = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
            normalized.append({"id": "ollama_" + uuid4().hex, "type": "function", "function": {
                "name": function["name"], "arguments": arguments,
            }})
        result["tool_calls"] = normalized
    # Pole thinking nie jest ujawniane ani dołączane do następnych wiadomości.
    return result
