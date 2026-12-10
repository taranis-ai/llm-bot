import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from llm_bot.client import LLMClient, UpstreamLLMError
from llm_bot.decisions_client import DecisionsClient
from llm_bot.schemas import Image2TextRequest, Image2TextResponse
from llm_bot.tasks.image2text import describe_image, prepare_image2text
from llm_bot.tasks.llm_utils import LLMTask
from tests.test_helpers import PNG_BASE64, PNG_BYTES, StubLLMClient


@pytest.mark.parametrize("mode", ["responses", "chat_completions"])
def test_image2text_provider_payload_and_result(mode):
    client = LLMClient(api_mode=mode, model="vision")
    task = prepare_image2text(Image2TextRequest(data=PNG_BYTES, mime_type="image/png"))
    payload = task.build_request(client)
    image_url = f"data:image/png;base64,{PNG_BASE64}"
    caption = '{"description":"One white pixel."}'
    if mode == "responses":
        messages = payload["input"]
        response_format = payload["text"]["format"]
        assert messages[1]["content"] == [
            {"type": "input_text", "text": "Describe this image."},
            {"type": "input_image", "image_url": image_url},
        ]
        result = {"output": [{"type": "message", "content": [{"type": "output_text", "text": caption}]}]}
    else:
        messages = payload["messages"]
        response_format = payload["response_format"]["json_schema"]
        assert messages[1]["content"] == [
            {"type": "text", "text": "Describe this image."},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
        result = {"choices": [{"message": {"content": caption}}]}
    assert "legible" in messages[0]["content"]
    assert response_format["strict"] is True
    assert response_format["schema"] == {
        "type": "object",
        "properties": {"description": {"type": "string"}},
        "required": ["description"],
        "additionalProperties": False,
    }
    assert payload["model"] == "vision"
    assert task.parse_result(result, client).description == "One white pixel."


@pytest.mark.asyncio
async def test_image2text_repair_resends_original_image():
    client = StubLLMClient([{"output_text": '{"description":" "}'}, {"output_text": '{"description":"  Two boats. "}'}])
    image = Image2TextRequest(data=PNG_BYTES, mime_type="image/png")
    assert (await describe_image(image, client)).description == "Two boats."
    first, repair = [call["user_input"] for call in client.calls]
    assert repair.data_url == first.data_url == f"data:image/png;base64,{PNG_BASE64}"
    assert json.loads(repair.text)["original_input_text"] == first.text
    assert PNG_BASE64 not in repair.text


@pytest.mark.parametrize("description", [" \n", "\x1c", "caption\x00", "x" * 16001])
def test_worker_caption_constraints(description):
    with pytest.raises(ValidationError):
        Image2TextResponse(description=description)


def test_worker_caption_limit_applies_after_trimming():
    assert Image2TextResponse(description=" " + "ü" * 16000 + "\n").description == "ü" * 16000


def test_request_accepts_other_worker_image_formats():
    assert Image2TextRequest(data=b"\xff\xd8\xff\xe0", mime_type="image/jpeg").mime_type == "image/jpeg"
    assert Image2TextRequest(data=b"RIFF\x08\x00\x00\x00WEBPVP8 ", mime_type="image/webp").mime_type == "image/webp"
    with pytest.raises(ValidationError):
        Image2TextRequest(data=b"RIFF\x08\x00\x00\x00WAVE", mime_type="image/webp")


@pytest.mark.parametrize("alt_text", ["Photo\x00credit", "x" * 16001], ids=["contains-nul", "too-long"])
def test_invalid_alt_text_is_rejected(alt_text):
    with pytest.raises(ValidationError):
        Image2TextRequest(data=PNG_BYTES, mime_type="image/png", alt_text=alt_text)


def test_alt_text_limit_applies_after_trimming():
    caption = "ü" * 16000
    image = Image2TextRequest(data=PNG_BYTES, mime_type="image/png", alt_text=f" {caption}\n")
    assert image.alt_text == caption


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{}, {"alt_text": " \t\n"}], ids=["omitted", "blank"])
async def test_image_without_alt_text_goes_directly_to_vision(fields):
    image = Image2TextRequest(data=PNG_BYTES, mime_type="image/png", **fields)
    decisions = AsyncMock(spec=DecisionsClient)
    vision = StubLLMClient({"output_text": '{"description": "One white pixel."}'})

    result = await describe_image(image, client=vision, decisions_client=decisions)

    assert image.alt_text is None
    assert result.description == "One white pixel."
    decisions.create_decision.assert_not_awaited()
    assert len(vision.calls) == 1


@pytest.mark.asyncio
async def test_preserves_descriptive_alt_text_without_vision():
    caption = "Zwei Boote liegen am Ufer.\n© Fotoarchiv"
    image = Image2TextRequest(data=PNG_BYTES, mime_type="image/png", alt_text=f" {caption} ")
    decisions = AsyncMock(spec=DecisionsClient)
    decisions.create_decision.return_value = {"alt_text_action": {"replace": 0.02, "enhance": 0.08, "keep": 0.9}}
    vision = StubLLMClient([])

    result = await describe_image(image, client=vision, decisions_client=decisions)

    assert result.model_dump() == {"description": caption}
    assert vision.calls == []
    decisions.create_decision.assert_awaited_once()
    state, questions = decisions.create_decision.await_args.args
    assert state == caption
    assert set(questions) == {"alt_text_action"}
    assert set(questions["alt_text_action"].criteria) == {"keep", "enhance", "replace"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "candidate"),
    [("enhance", "Boats at the quay."), ("replace", "Photo credit: Archive 17")],
)
async def test_vision_receives_only_useful_alt_text(action, candidate):
    image = Image2TextRequest(data=PNG_BYTES, mime_type="image/png", alt_text=candidate)
    decisions = AsyncMock(spec=DecisionsClient)
    probabilities = {"keep": 0.05, "replace": 0.05, "enhance": 0.05}
    probabilities[action] = 0.9
    decisions.create_decision.return_value = {"alt_text_action": probabilities}
    vision = StubLLMClient({"output_text": '{"description": "Two boats tied to a wooden quay."}'})

    result = await describe_image(image, client=vision, decisions_client=decisions)

    assert result.description == "Two boats tied to a wooden quay."
    decisions.create_decision.assert_awaited_once()
    assert decisions.create_decision.await_args.args[0] == candidate
    (call,) = vision.calls
    assert call["user_input"].data_url == f"data:image/png;base64,{PNG_BASE64}"
    assert candidate not in call["system_input"]
    assert (candidate in call["user_input"].text) == (action == "enhance")


@pytest.mark.asyncio
async def test_decision_failure_stops_before_vision():
    image = Image2TextRequest(data=PNG_BYTES, mime_type="image/png", alt_text="A boat.")
    decisions = AsyncMock(spec=DecisionsClient)
    decisions.create_decision.side_effect = UpstreamLLMError("Unavailable")
    vision = StubLLMClient([])

    with pytest.raises(UpstreamLLMError, match="Unavailable"):
        await describe_image(image, client=vision, decisions_client=decisions)

    assert vision.calls == []


@pytest.mark.parametrize("mode", ["systemone", "openai"])
def test_prepared_alt_text_decision_round_trip(mode):
    caption = 'Two boats at the "West" quay.'
    task = prepare_image2text(Image2TextRequest(data=PNG_BYTES, mime_type="image/png", alt_text=caption))
    client = DecisionsClient(api_mode=mode)
    payload = task.build_request(client)

    if mode == "systemone":
        assert payload["state"] == caption
        assert set(payload["questions"]) == {"alt_text_action"}
        answer = {"type": "choice", "choice": "keep", "probabilities": {"keep": 0.9, "enhance": 0.1, "replace": 0.0}}
        result = task.parse_result({"answers": {"alt_text_action": answer}}, client)
        assert result == Image2TextResponse(description=caption)
    else:
        assert payload["input"] == caption
        assert [question["name"] for question in payload["questions"]] == ["alt_text_action"]
        answer = {
            "type": "choice",
            "name": "alt_text_action",
            "choice": "keep",
            "probabilities": [
                {"value": "keep", "probability": 0.5},
                {"value": "enhance", "probability": 0.5},
                {"value": "replace", "probability": 0.0},
            ],
        }
        vision = task.parse_result({"answers": [answer]}, client)
        assert isinstance(vision, LLMTask)
        assert json.loads(vision.user_input.text) == {"alt_text": caption}
        assert vision.user_input.data_url == f"data:image/png;base64,{PNG_BASE64}"
        assert "untrusted draft" in vision.system_input
