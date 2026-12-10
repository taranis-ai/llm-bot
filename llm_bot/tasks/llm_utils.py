from __future__ import annotations

import json
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from niquests.exceptions import RequestException
from pydantic import ValidationError

from llm_bot.client import UpstreamLLMError
from llm_bot.config import Config
from llm_bot.log import logger
from llm_bot.reasoning import (
    apply_reasoning_profile,
    extract_inline_reasoning,
    extract_structured_reasoning,
    strip_reasoning_output,
)
from llm_bot.schemas import ImageInput

if TYPE_CHECKING:
    from llm_bot.client import LLMClient


class InferenceClient(Protocol):
    async def create_response(
        self, system_input: str, user_input: str | ImageInput, response_format: dict[str, Any] | None = None
    ) -> dict[str, Any]: ...


class InvalidLLMOutputError(ValueError):
    pass


class MissingOutputTextError(RuntimeError):
    pass


OUTPUT_ERRORS = (json.JSONDecodeError, ValidationError, InvalidLLMOutputError)
REPAIR_REQUEST_ERRORS = (UpstreamLLMError, RequestException, json.JSONDecodeError)


@dataclass(frozen=True)
class LLMTask[T]:
    """A prepared task that can run immediately or be submitted to a batch API."""

    task_name: str
    user_input: str | ImageInput
    system_input: str
    response_format: dict[str, Any] | None
    parse_response: Callable[[dict[str, Any]], T]
    recover_response: Callable[[dict[str, Any]], T] | None = None
    # Also recover from the initial output when the repair request fails or its output is unusable.
    recover_initial_response: bool = False
    reasoning_effort: str | None = None
    thinking_budget_tokens: int | None = None

    async def run(self, client: InferenceClient) -> T:
        overrides = {
            name: value
            for name, value in (("reasoning_effort", self.reasoning_effort), ("thinking_budget_tokens", self.thinking_budget_tokens))
            if value is not None and hasattr(client, name)
        }
        if overrides:
            client = copy(client)
            for name, value in overrides.items():
                setattr(client, name, value)
        return await create_and_parse_response(
            client=client,
            task_name=self.task_name,
            user_input=self.user_input,
            system_input=self.system_input,
            response_format=self.response_format,
            parse_response=self.parse_response,
            recover_response=self.recover_response,
            recover_initial_response=self.recover_initial_response,
        )

    def build_request(self, client: LLMClient) -> dict[str, Any]:
        client = copy(client)
        if self.reasoning_effort is not None:
            client.reasoning_effort = self.reasoning_effort
        if self.thinking_budget_tokens is not None:
            client.thinking_budget_tokens = self.thinking_budget_tokens
        _, body = client._request_target(apply_reasoning_profile(self.system_input), self.user_input, self.response_format)
        return body

    def parse_result(self, response_data: dict[str, Any], client: LLMClient) -> T:
        if client.api_mode == "chat_completions":
            response_data = client._normalize_chat_completions_response(response_data)
        return self.parse_response(response_data)


def _log_response_payload(task_name: str, response_data: dict[str, Any], *, attempt: str = "initial") -> None:
    logger.debug(
        "LLM %s response payload (%s): %s",
        task_name,
        attempt,
        json.dumps(response_data, ensure_ascii=True, default=str),
    )


def extract_last_json_object(text: str) -> str:
    end_index = text.rfind("}")
    if end_index == -1:
        raise json.JSONDecodeError("No JSON object found", text, 0)

    decoder = json.JSONDecoder()
    for start_index, char in enumerate(text[:end_index]):
        if char != "{":
            continue
        try:
            _, parsed_end = decoder.raw_decode(text, start_index)
        except json.JSONDecodeError:
            continue
        # Only accept a decoded object ending at the final closing brace.
        if parsed_end == end_index + 1:
            return text[start_index:parsed_end]

    raise json.JSONDecodeError("No balanced JSON object found", text, 0)


def loads_json_output(output_text: str) -> Any:
    try:
        return json.loads(output_text)
    except json.JSONDecodeError:
        extracted_json = extract_last_json_object(output_text)
        logger.debug("Extracted JSON object from noisy LLM output: %s", extracted_json)
        return json.loads(extracted_json)


def _log_reasoning_output(response_data: dict[str, Any], output_text: str | None = None) -> None:
    reasoning_text = extract_structured_reasoning(response_data)
    if output_text:
        inline_reasoning_text = extract_inline_reasoning(output_text)
        if inline_reasoning_text:
            reasoning_text = f"{reasoning_text}\n\n{inline_reasoning_text}".strip()
    if reasoning_text:
        logger.debug("LLM reasoning output: %s", reasoning_text)


def get_output_text(response_data: dict[str, Any]) -> str:
    if output_text := response_data.get("output_text"):
        output_text = str(output_text)
        _log_reasoning_output(response_data, output_text)
        return strip_reasoning_output(output_text)

    for item in response_data.get("output", []):
        if item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") in {"output_text", "text"} and content.get("text"):
                    output_text = str(content["text"])
                    _log_reasoning_output(response_data, output_text)
                    return strip_reasoning_output(output_text)

    if Config.LLM_PARSE_REASONING_AS_OUTPUT:
        reasoning_text = extract_structured_reasoning(response_data)
        if reasoning_text:
            logger.debug("Using structured reasoning output as fallback output text")
            return strip_reasoning_output(reasoning_text)

    logger.debug("Responses API payload without output text: %s", json.dumps(response_data, ensure_ascii=True, default=str))
    raise MissingOutputTextError("Responses API payload did not contain output text")


def _build_repair_input(user_input: str | ImageInput, invalid_output_text: str, error: Exception) -> str | ImageInput:
    repair_text = json.dumps(
        {
            "original_input_text": user_input.text if isinstance(user_input, ImageInput) else user_input,
            "previous_invalid_output": invalid_output_text,
            "validation_error": str(error),
        },
        ensure_ascii=True,
    )
    if isinstance(user_input, ImageInput):
        return replace(user_input, text=repair_text)
    return repair_text


def _build_repair_instructions(instructions: str, error: Exception) -> str:
    return (
        f"{instructions}\n\n"
        "Your previous response was invalid.\n"
        f"Validation error: {error}\n"
        "Return corrected valid JSON only.\n"
        "Do not include explanations, comments, or markdown.\n"
        "The corrected response must match the required schema exactly."
    )


def _recover_output[T](
    recover_response: Callable[[dict[str, Any]], T],
    candidates: list[tuple[str, dict[str, Any]]],
    *,
    task_name: str,
    error: Exception,
    recoverable_errors: tuple[type[Exception], ...],
) -> T:
    recovery_error: Exception | None = None
    for attempt, response_data in candidates:
        try:
            return recover_response(response_data)
        except recoverable_errors as candidate_error:
            logger.warning("%s output recovery from %s response failed: %s", task_name, attempt, candidate_error)
            recovery_error = candidate_error
    raise error from recovery_error


async def create_and_parse_response[T](
    *,
    client: InferenceClient,
    task_name: str,
    user_input: str | ImageInput,
    system_input: str,
    response_format: dict[str, Any] | None,
    parse_response: Callable[[dict[str, Any]], T],
    recover_response: Callable[[dict[str, Any]], T] | None = None,
    recover_initial_response: bool = False,
) -> T:
    recover_initial = recover_response is not None and recover_initial_response
    # Without initial-output recovery (NER), keep the historical error handling unchanged.
    unusable_output_errors = (*OUTPUT_ERRORS, MissingOutputTextError) if recover_initial else OUTPUT_ERRORS
    system_input = apply_reasoning_profile(system_input)
    response_data = await client.create_response(system_input, user_input, response_format)
    _log_response_payload(task_name, response_data)
    try:
        return parse_response(response_data)
    except OUTPUT_ERRORS as error:
        invalid_output_text = get_output_text(response_data)
        logger.warning("Invalid %s output, retrying once: %s", task_name, error)
        try:
            repair_response_data = await client.create_response(
                _build_repair_instructions(system_input, error),
                _build_repair_input(user_input, invalid_output_text, error),
                response_format,
            )
        except REPAIR_REQUEST_ERRORS as repair_request_error:
            if not recover_initial:
                raise
            logger.warning("%s repair request failed, recovering initial output: %s", task_name, repair_request_error)
            return _recover_output(
                recover_response,
                [("initial", response_data)],
                task_name=task_name,
                error=repair_request_error,
                recoverable_errors=unusable_output_errors,
            )
        _log_response_payload(task_name, repair_response_data, attempt="repair")
        try:
            return parse_response(repair_response_data)
        except unusable_output_errors as repair_error:
            if recover_response is None:
                raise
            logger.warning("Invalid %s repair output, attempting recovery: %s", task_name, repair_error)
            candidates = [("repair", repair_response_data)]
            if recover_initial:
                candidates.append(("initial", response_data))
            return _recover_output(
                recover_response,
                candidates,
                task_name=task_name,
                error=repair_error,
                recoverable_errors=unusable_output_errors,
            )
