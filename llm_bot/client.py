import json
from typing import Any

from niquests import AsyncSession
from niquests.exceptions import HTTPError, RequestException

from llm_bot.config import Config
from llm_bot.errors import UpstreamLLMError
from llm_bot.schemas import ImageInput

__all__ = ["LLMClient", "UpstreamLLMError"]


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        api_mode: str | None = None,
        timeout: int | None = None,
        reasoning_effort: str | None = None,
        thinking_budget_tokens: int | None = None,
    ) -> None:
        self.base_url = (base_url or Config.LLM_BASE_URL).rstrip("/")
        self.api_key = Config.LLM_API_KEY if api_key is None else api_key
        self.model = model or Config.LLM_MODEL
        self.api_mode = api_mode or Config.LLM_API_MODE
        self.timeout = timeout or Config.LLM_TIMEOUT
        self.reasoning_effort = reasoning_effort
        self.thinking_budget_tokens = thinking_budget_tokens

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _extract_error_message(response_text: str) -> str:
        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError:
            return response_text

        if isinstance(payload, dict):
            error_value = payload.get("error")
            if isinstance(error_value, dict):
                for key in ("message", "detail", "error"):
                    value = error_value.get(key)
                    if value:
                        return str(value)
            if isinstance(error_value, str) and error_value:
                return error_value
            for key in ("message", "detail", "error"):
                value = payload.get(key)
                if value:
                    return str(value)

        return response_text

    def _build_responses_payload(
        self,
        system_input: str,
        user_input: str | ImageInput,
        response_format: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if isinstance(user_input, ImageInput):
            content = [
                {"type": "input_text", "text": user_input.text},
                {"type": "input_image", "image_url": user_input.data_url},
            ]
        else:
            content = user_input
        payload: dict[str, Any] = {
            "input": [
                {"role": "system", "content": system_input},
                {"role": "user", "content": content},
            ],
        }
        if self.model:
            payload["model"] = self.model
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if self.thinking_budget_tokens is not None:
            payload["thinking_budget_tokens"] = self.thinking_budget_tokens
        if response_format is not None:
            payload["text"] = {"format": response_format}
        return payload

    def _build_chat_completions_payload(
        self,
        system_input: str,
        user_input: str | ImageInput,
        response_format: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if isinstance(user_input, ImageInput):
            content = [
                {"type": "text", "text": user_input.text},
                {"type": "image_url", "image_url": {"url": user_input.data_url}},
            ]
        else:
            content = user_input
        payload: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_input},
                {"role": "user", "content": content},
            ],
        }
        if self.model:
            payload["model"] = self.model
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.thinking_budget_tokens is not None:
            payload["thinking_budget_tokens"] = self.thinking_budget_tokens
        if response_format is not None and response_format.get("type") == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_format["name"],
                    "strict": response_format.get("strict", False),
                    "schema": response_format["schema"],
                },
            }
        return payload

    @staticmethod
    def _normalize_chat_completions_response(response_data: dict[str, Any]) -> dict[str, Any]:
        choices = response_data.get("choices")
        if not isinstance(choices, list) or not choices:
            return response_data
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, list):
            text_parts = [str(item.get("text")) for item in content if isinstance(item, dict) and item.get("text")]
            content = "".join(text_parts) if text_parts else None
        if not isinstance(content, str):
            return response_data
        normalized: dict[str, Any] = {"output_text": content}
        # Callers record token usage from the raw provider value; keep it unchanged.
        if "usage" in response_data:
            normalized["usage"] = response_data["usage"]
        return normalized

    def _request_target(
        self,
        system_input: str,
        user_input: str | ImageInput,
        response_format: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        if self.api_mode == "chat_completions":
            return "/chat/completions", self._build_chat_completions_payload(system_input, user_input, response_format)
        return "/responses", self._build_responses_payload(system_input, user_input, response_format)

    async def create_response(
        self,
        system_input: str,
        user_input: str | ImageInput,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        path, payload = self._request_target(system_input, user_input, response_format)

        async with AsyncSession(base_url=self.base_url, headers=self._headers()) as session:
            try:
                response = await session.post(path, json=payload, timeout=self.timeout)
            except RequestException as exc:
                # Callers only handle UpstreamLLMError, so transport failures must not leak niquests types.
                raise UpstreamLLMError(f"LLM request failed: {type(exc).__name__}") from exc
            try:
                response.raise_for_status()
            except HTTPError as exc:
                error_message = self._extract_error_message(response.text)
                raise UpstreamLLMError(error_message) from exc
            response_data = json.loads(response.text)
            if self.api_mode == "chat_completions":
                return self._normalize_chat_completions_response(response_data)
            return response_data
