import json
from asyncio import wait_for
from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from werkzeug.datastructures import FileStorage
from werkzeug.test import encode_multipart

from llm_bot.client import UpstreamLLMError
from llm_bot.schemas import (
    MAX_IMAGE_BYTES,
    ChatResponse,
    EntityRelationshipExtractionResponse,
    GraphQueryGenerationResponse,
    HragResponse,
    Image2TextResponse,
    LinkedNerResponse,
    NerResponse,
    SentimentResponse,
    SummarizeResponse,
    TitleResponse,
    TranslateResponse,
)
from llm_bot.tasks.entity_linking import UnsupportedLinkingModeError
from llm_bot.tasks.ner import UnsupportedEntityTypesError
from tests.test_helpers import PNG_BYTES, StubLLMClient, StubLookupClient


@pytest.mark.parametrize("linking_mode", ["llm", "deterministic"])
async def test_ner_link_endpoint_returns_empty_entities(app, monkeypatch, linking_mode):
    client = StubLLMClient({"output_text": "{}"})
    lookup_client = StubLookupClient()
    monkeypatch.setattr("llm_bot.tasks.ner_link.LLMClient", lambda **kwargs: client)
    monkeypatch.setattr("llm_bot.tasks.entity_linking.LookupClient", lambda: lookup_client)
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "")

    response = await app.test_client().post("/ner-link", json={"text": "Nothing named here.", "linking_mode": linking_mode})

    assert response.status_code == 200
    assert await response.get_json() == {"entities": []}
    assert len(client.calls) == 1
    assert lookup_client.calls == []


async def test_health_endpoint(app):
    test_client = app.test_client()

    response = await test_client.get("/health")
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"status": "ok"}


async def test_info_endpoint(app, monkeypatch):
    monkeypatch.setattr("llm_bot.routes.Config.LLM_REASONING_PROFILE", "gemma")
    monkeypatch.setattr("llm_bot.routes.Config.LOOKUP_BASE_URL", "https://lookup.example")
    monkeypatch.setattr("llm_bot.routes.Config.NER_LINKING_ENABLED", True)
    monkeypatch.setattr("llm_bot.routes.Config.DECISIONS_URL", "https://private.example/decisions?key=url-secret")
    monkeypatch.setattr("llm_bot.routes.Config.DECISIONS_API_KEY", "decision-secret")
    monkeypatch.setattr("llm_bot.routes.Config.DECISIONS_MODEL", "decision-model")
    monkeypatch.setattr("llm_bot.routes.__version__", "9.9.9")

    test_client = app.test_client()
    response = await test_client.get("/info")
    body = await response.get_json()

    assert response.status_code == 200
    assert body["package_name"] == "llm_bot"
    assert body["package_version"] == "9.9.9"
    assert body["reasoning_profiles"]["gemma"]["description"] == "Prefixes the system prompt with <|think|>"
    assert body["linking_modes"] == ["deterministic", "llm"]
    assert body["endpoints"]["docs"] == "/docs"
    assert body["endpoints"]["openapi"] == "/openapi.yaml"
    assert body["endpoints"]["sentiment"] == "/sentiment"
    assert body["endpoints"]["classify"] == "/classify"
    assert body["endpoints"]["cybersec_classification"] == "/cybersec-classification"
    assert body["endpoints"]["title"] == "/title"
    assert body["endpoints"]["translate"] == "/translate"
    assert body["endpoints"]["entity_relation_extraction"] == "/entity-relation-extraction"
    assert body["endpoints"]["graph_query_generation"] == "/graph-query-generation"
    assert body["endpoints"]["embed"] == "/embed"
    assert body["endpoints"]["image2text"] == "/image2text"
    assert body["endpoints"]["chat"] == "/chat"
    assert body["endpoints"]["hrag"] == "/hrag"
    assert body["current"]["llm_reasoning_profile"] == "gemma"
    assert body["current"]["lookup_base_url_configured"] is True
    assert body["current"]["ner_linking_enabled"] is True
    assert "embedding_base_url_configured" in body["current"]
    assert body["current"]["decisions_url_configured"] is True
    assert body["current"]["decisions_model"] == "decision-model"
    assert "decision-secret" not in str(body)
    assert "url-secret" not in str(body)


@pytest.mark.parametrize(
    "text,expected", [("Example", {"embedding": [1.0, 0.0]}), (["One", "Two"], {"embeddings": [[1.0, 0.0], [0.0, 1.0]]})]
)
async def test_embedding_endpoint(app, monkeypatch, text, expected):
    single = AsyncMock(return_value=[1, 0])
    batch = AsyncMock(return_value=[[1, 0], [0, 1]])
    monkeypatch.setattr("llm_bot.embedding_client.EmbeddingClient.create_embedding", single)
    monkeypatch.setattr("llm_bot.embedding_client.EmbeddingClient.create_embeddings", batch)
    client = app.test_client()
    response = await client.post("/embed", json={"text": text, "dimensions": 2})
    assert response.status_code == 200
    assert await response.get_json() == expected
    (single if isinstance(text, str) else batch).assert_awaited_once_with(text, dimensions=2)
    for invalid in ({"text": " "}, {"text": ["One", ""]}, {"text": []}, {"text": "One", "dimensions": 0}):
        assert (await client.post("/embed", json=invalid)).status_code == 400
    single.side_effect = RuntimeError("private provider text")
    response = await client.post("/embed", json={"text": "Example"})
    assert response.status_code == 502
    assert await response.get_json() == {"error": "Failed to create embedding"}
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "service-key")
    assert (await client.post("/embed", json={"text": "Example"})).status_code == 401


async def test_openapi_endpoint(app, monkeypatch):
    monkeypatch.setattr("llm_bot.routes.__version__", "9.9.9")

    test_client = app.test_client()

    response = await test_client.get("/openapi.yaml")
    body = await response.get_data(as_text=True)

    assert response.status_code == 200
    assert response.mimetype == "application/yaml"
    assert "openapi: 3.1.0" in body
    assert "version: 9.9.9" in body
    assert "/docs:" in body
    assert "/classify:" in body
    assert "/entity-relation-extraction:" in body
    assert "/embed:" in body
    assert "/image2text:" in body
    assert "/graph-query-generation:" in body


async def test_image2text_endpoint(app, monkeypatch):
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "service-key")
    provider = AsyncMock(return_value={"output_text": '{"description": "  A chart.  "}'})
    monkeypatch.setattr("llm_bot.client.LLMClient.create_response", provider)
    client = app.test_client()
    headers = {"Content-Type": "image/png", "Authorization": "Bearer service-key"}
    png = PNG_BYTES

    assert (await client.post("/image2text", data=png)).status_code == 401
    for data, mime_type, status in (
        (b"", "image/png", 400),
        (png, "image/jpeg", 400),
        (png, "image/svg+xml", 415),
        (png.ljust(MAX_IMAGE_BYTES + 1, b"x"), "image/png", 413),
    ):
        response = await client.post("/image2text", data=data, headers={**headers, "Content-Type": mime_type})
        assert response.status_code == status
    provider.assert_not_awaited()

    response = await client.post("/image2text/", data=png, headers=headers)
    assert response.status_code == 200
    assert await response.get_json() == {"description": "A chart."}
    provider.side_effect = UpstreamLLMError("private provider data")
    response = await client.post("/image2text", data=png, headers=headers)
    assert response.status_code == 502
    assert await response.get_json() == {"error": "Failed to describe image"}


async def test_image2text_multipart_forwards_image_and_alt_text(app, monkeypatch):
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "")
    description = "📷" * 16_000
    data = PNG_BYTES.ljust(MAX_IMAGE_BYTES, b"x")
    describe = AsyncMock(return_value=Image2TextResponse(description=description))
    monkeypatch.setattr("llm_bot.routes.describe_image", describe)
    boundary, body = encode_multipart(
        {"image": FileStorage(BytesIO(data), filename="image.png", content_type="image/png"), "alt_text": description}
    )
    response = await app.test_client().post("/image2text", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})

    assert response.status_code == 200
    assert await response.get_json() == {"description": description}
    (image,) = describe.await_args.args
    assert (image.data, image.mime_type, image.alt_text) == (data, "image/png", description)


async def test_image2text_multipart_decision_failures_are_private(app, monkeypatch):
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "")
    monkeypatch.setattr("llm_bot.routes.Config.DECISIONS_URL", "")
    vision = AsyncMock()
    monkeypatch.setattr("llm_bot.client.LLMClient.create_response", vision)
    boundary, body = encode_multipart(
        {"image": FileStorage(BytesIO(PNG_BYTES), filename="pixel.png", content_type="image/png"), "alt_text": "private alt text"}
    )
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    client = app.test_client()
    missing_url = await client.post("/image2text", data=body, headers=headers)
    decisions = AsyncMock(side_effect=UpstreamLLMError("provider echoed private alt text"))
    monkeypatch.setattr("llm_bot.decisions_client.DecisionsClient.create_decision", decisions)
    provider_error = await client.post("/image2text", data=body, headers=headers)

    for response in (missing_url, provider_error):
        assert response.status_code == 502
        assert await response.get_json() == {"error": "Failed to describe image"}
    decisions.assert_awaited_once()
    vision.assert_not_awaited()


async def test_image2text_rejects_invalid_multipart_before_inference(app, monkeypatch):
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "")
    describe = AsyncMock()
    monkeypatch.setattr("llm_bot.routes.describe_image", describe)

    def file(data=PNG_BYTES, mime_type="image/png"):
        return FileStorage(BytesIO(data), filename="image", content_type=mime_type)

    for fields, status in (
        ({"alt_text": "A boat"}, 400),
        ({"image": "not a file"}, 400),
        ({"image": [file(), file()]}, 400),
        ({"image": file(), "unknown": "field"}, 400),
        ({"image": file(), "alt_text": ["one", "two"]}, 413),
        ({"image": file(), "alt_text": "private-alt-text\x00"}, 400),
        ({"image": file(b"bad signature")}, 400),
        ({"image": file(mime_type="image/svg+xml")}, 415),
        ({"image": file(PNG_BYTES.ljust(MAX_IMAGE_BYTES + 1, b"x"))}, 413),
    ):
        boundary, body = encode_multipart(fields)
        response = await app.test_client().post(
            "/image2text", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
        )
        assert response.status_code == status
        assert "private-alt-text" not in await response.get_data(as_text=True)
    describe.assert_not_awaited()


@pytest.mark.parametrize(("mime_type", "overhead"), [("image/png", 0), ("multipart/form-data; boundary=x", 128 * 1024)])
async def test_image2text_rejects_chunked_upload_before_end(app, monkeypatch, mime_type, overhead):
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "")
    monkeypatch.setattr("llm_bot.routes.MAX_IMAGE_BYTES", len(PNG_BYTES))
    describe = AsyncMock()
    monkeypatch.setattr("llm_bot.routes.describe_image", describe)

    async with app.test_client().request("/image2text", method="POST", headers={"Content-Type": mime_type}) as upload:
        await upload.send(PNG_BYTES)
        await upload.send(b"x" * (overhead + 1))
        # A streaming client can receive the rejection before it finishes sending the body.
        await wait_for(upload.receive(), timeout=2)
        assert upload.status_code == 413
    describe.assert_not_awaited()


async def test_docs_endpoint(app):
    test_client = app.test_client()

    response = await test_client.get("/docs")
    body = await response.get_data(as_text=True)

    assert response.status_code == 200
    assert response.mimetype == "text/html"
    assert 'url: "/openapi.yaml"' in body
    assert "SwaggerUIBundle" in body


async def test_chat_endpoint(app, monkeypatch):
    async def fake_chat(request_model):
        assert request_model.message == "Hello"
        assert request_model.messages[0].role == "assistant"
        assert request_model.reasoning_effort == "high"
        return ChatResponse(answer="Hello there.", model="example-model")

    monkeypatch.setattr("llm_bot.routes.chat", fake_chat)

    test_client = app.test_client()
    response = await test_client.post(
        "/chat",
        json={
            "message": "Hello",
            "messages": [{"role": "assistant", "content": "How can I help?"}],
            "reasoning_effort": "high",
        },
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"answer": "Hello there.", "model": "example-model"}


async def test_chat_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/chat", json={"message": ""})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid chat request payload"}


async def test_hrag_endpoint(app, monkeypatch):
    async def fake_answer_with_hrag(request_model):
        assert request_model.question == "Who operates the service?"
        assert request_model.passages[0].source == "report.pdf#page=2"
        assert request_model.graph_facts[0].id == "fact-1"
        return HragResponse(
            answer="Example Corp operates it.",
            citations=["passage-1", "fact-1"],
            insufficient_evidence=False,
        )

    monkeypatch.setattr(
        "llm_bot.routes.answer_with_hrag",
        fake_answer_with_hrag,
    )

    test_client = app.test_client()
    response = await test_client.post(
        "/hrag",
        json={
            "question": "Who operates the service?",
            "passages": [
                {
                    "id": "passage-1",
                    "source": "report.pdf#page=2",
                    "text": "Example Corp operates the service.",
                }
            ],
            "graph_facts": [
                {
                    "id": "fact-1",
                    "source": "graph://service/42",
                    "fact": "Example Corp -[OPERATES]-> Service 42",
                }
            ],
        },
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {
        "answer": "Example Corp operates it.",
        "citations": ["passage-1", "fact-1"],
        "insufficient_evidence": False,
    }


async def test_hrag_endpoint_rejects_duplicate_evidence_ids(app):
    test_client = app.test_client()
    response = await test_client.post(
        "/hrag",
        json={
            "question": "What happened?",
            "passages": [{"id": "same", "source": "document", "text": "A passage"}],
            "graph_facts": [{"id": "same", "source": "graph", "fact": "A fact"}],
        },
    )
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid HRAG request payload"}


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": " \n\t"}, {"text": "News", "reasoning_effort": "high"}])
async def test_classify_endpoint_rejects_invalid_payload(app, monkeypatch, payload):
    monkeypatch.setattr("llm_bot.config.Config.API_KEY", "")
    response = await app.test_client().post("/classify", json=payload)

    assert response.status_code == 400
    assert await response.get_json() == {"error": "Invalid classify request payload"}


async def test_classify_requires_configured_api_key(app, monkeypatch):
    monkeypatch.setattr("llm_bot.config.Config.API_KEY", "incoming-key")
    response = await app.test_client().post("/classify", json={"text": "News"})

    assert response.status_code == 401
    assert await response.get_json() == {"error": "Unauthorized"}


async def test_classify_without_decisions_url_returns_processing_error(app, monkeypatch):
    monkeypatch.setattr("llm_bot.config.Config.API_KEY", "")
    monkeypatch.setattr("llm_bot.config.Config.DECISIONS_URL", "")
    response = await app.test_client().post("/classify", json={"text": "News"})

    assert response.status_code == 502
    assert await response.get_json() == {"error": "Failed to classify text"}


async def test_cybersec_classification_endpoint(app, monkeypatch):
    from llm_bot.schemas import CybersecClassificationResponse

    async def fake_classify_cybersecurity_text(request_model):
        assert request_model.text == "The newest development in malware automation is concerning."
        assert request_model.reasoning_effort == "high"
        assert request_model.thinking_budget_tokens == 64
        return CybersecClassificationResponse.model_validate({"cybersecurity": 0.91, "non-cybersecurity": 0.09})

    monkeypatch.setattr("llm_bot.routes.classify_cybersecurity_text", fake_classify_cybersecurity_text)

    test_client = app.test_client()
    response = await test_client.post(
        "/cybersec-classification",
        json={
            "text": "The newest development in malware automation is concerning.",
            "reasoning_effort": "high",
            "thinking_budget_tokens": 64,
        },
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"cybersecurity": 0.91, "non-cybersecurity": 0.09}


async def test_cybersec_classification_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/cybersec-classification", json={})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid cybersec classification request payload"}


async def test_title_endpoint(app, monkeypatch):
    async def fake_generate_title(request_model):
        assert request_model.news_items[0].title == "Story title"
        assert request_model.news_items[0].content == "Story text"
        assert request_model.language == "de"
        assert request_model.max_chars == 55
        assert request_model.reasoning_effort == "high"
        assert request_model.thinking_budget_tokens == 128
        return TitleResponse(title="Concise story title")

    monkeypatch.setattr("llm_bot.routes.generate_title", fake_generate_title)

    test_client = app.test_client()
    response = await test_client.post(
        "/title",
        json={
            "news_items": [{"title": "Story title", "content": "Story text", "language": "en"}],
            "language": "de",
            "max_chars": 55,
            "reasoning_effort": "high",
            "thinking_budget_tokens": 128,
        },
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"title": "Concise story title"}


async def test_title_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/title", json={})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid title request payload"}


async def test_translate_endpoint(app, monkeypatch):
    async def fake_translate_text(request_model):
        assert request_model.text == "Guten Morgen"
        assert request_model.target_language == "en"
        assert request_model.source_language == "de"
        return TranslateResponse(translation="Good morning")

    monkeypatch.setattr("llm_bot.routes.translate_text", fake_translate_text)

    test_client = app.test_client()
    response = await test_client.post(
        "/translate",
        json={"text": "Guten Morgen", "target_language": "en", "source_language": "de"},
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"translation": "Good morning"}


async def test_translate_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/translate", json={"text": "Bonjour"})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid translate request payload"}


async def test_api_key_required_rejects_missing_api_key(app, monkeypatch):
    async def fake_translate_text(request_model):
        return TranslateResponse(translation="Good morning")

    monkeypatch.setattr("llm_bot.routes.translate_text", fake_translate_text)
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "secret")

    test_client = app.test_client()
    response = await test_client.post(
        "/translate",
        json={"text": "Guten Morgen", "target_language": "en"},
    )
    body = await response.get_json()

    assert response.status_code == 401
    assert body == {"error": "Unauthorized"}


async def test_api_key_required_accepts_valid_api_key(app, monkeypatch):
    async def fake_translate_text(request_model):
        return TranslateResponse(translation="Good morning")

    monkeypatch.setattr("llm_bot.routes.translate_text", fake_translate_text)
    monkeypatch.setattr("llm_bot.routes.Config.API_KEY", "secret")

    test_client = app.test_client()
    response = await test_client.post(
        "/translate",
        json={"text": "Guten Morgen", "target_language": "en"},
        headers={"Authorization": "Bearer secret"},
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"translation": "Good morning"}


async def test_summarize_endpoint(app, monkeypatch):
    async def fake_summarize(request_model):
        assert request_model.news_items[0].title == "Story title"
        assert request_model.news_items[0].content == "Story text"
        assert request_model.language == "de"
        assert request_model.max_words == 25
        assert request_model.thinking_budget_tokens == 256
        return SummarizeResponse(summary="Condensed summary")

    monkeypatch.setattr("llm_bot.routes.summarize", fake_summarize)

    test_client = app.test_client()
    response = await test_client.post(
        "/summarize",
        json={
            "news_items": [{"title": "Story title", "content": "Story text", "language": "en"}],
            "language": "de",
            "max_words": 25,
            "thinking_budget_tokens": 256,
        },
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"summary": "Condensed summary"}


async def test_summarize_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/summarize", json={"max_words": 25})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid summarize request payload"}


async def test_ner_endpoint(app, monkeypatch):
    async def fake_extract_entities(request_model):
        assert request_model.text == "APT29 used Mimikatz."
        assert request_model.cybersecurity is True
        return NerResponse({"APT29": "GROUP", "Mimikatz": "TOOL"})

    monkeypatch.setattr("llm_bot.routes.extract_entities", fake_extract_entities)

    test_client = app.test_client()
    response = await test_client.post("/ner", json={"text": "APT29 used Mimikatz.", "cybersecurity": True})
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"APT29": "GROUP", "Mimikatz": "TOOL"}


async def test_ner_link_endpoint_returns_linked_response_in_deterministic_mode(app, monkeypatch):
    async def fake_extract_and_link(request_model):
        assert request_model.linking_mode == "deterministic"
        return LinkedNerResponse(
            entities=[
                {
                    "mention": "Apple",
                    "type": "ORG",
                    "wikidata_qid": "Q312",
                    "wikidata_label": "Apple Inc.",
                    "wikidata_description": "American technology company",
                    "matched_alias": "Apple",
                    "match_type": "alias",
                    "score": 0.98,
                    "candidate_count": 1,
                }
            ]
        )

    monkeypatch.setattr("llm_bot.routes.extract_and_link", fake_extract_and_link)

    test_client = app.test_client()
    response = await test_client.post(
        "/ner-link",
        json={"text": "Apple released a new device.", "linking_mode": "deterministic"},
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {
        "entities": [
            {
                "mention": "Apple",
                "type": "ORG",
                "wikidata_qid": "Q312",
                "wikidata_label": "Apple Inc.",
                "wikidata_description": "American technology company",
                "matched_alias": "Apple",
                "match_type": "alias",
                "score": 0.98,
                "candidate_count": 1,
            }
        ]
    }


async def test_link_endpoint_returns_linked_response(app, monkeypatch):
    async def fake_link_entities(request_model):
        assert request_model.text == "Apple announced a new device in Cupertino."
        assert request_model.linking_mode == "deterministic"
        return LinkedNerResponse(
            entities=[
                {
                    "mention": "Apple",
                    "type": "ORG",
                    "wikidata_qid": "Q312",
                    "wikidata_label": "Apple Inc.",
                    "wikidata_description": "American technology company",
                    "matched_alias": "Apple",
                    "match_type": "alias",
                    "score": 0.98,
                    "candidate_count": 1,
                },
                {
                    "mention": "Cupertino",
                    "type": "GPE",
                    "wikidata_qid": "Q189471",
                    "wikidata_label": "Cupertino",
                    "wikidata_description": "city in California",
                    "matched_alias": "Cupertino",
                    "match_type": "label",
                    "score": 0.97,
                    "candidate_count": 1,
                },
            ]
        )

    monkeypatch.setattr("llm_bot.routes.link_entities", fake_link_entities)

    test_client = app.test_client()
    response = await test_client.post(
        "/link",
        json={
            "text": "Apple announced a new device in Cupertino.",
            "language": "en",
            "linking_mode": "deterministic",
            "entities": [
                {"mention": "Apple", "type": "ORG"},
                {"mention": "Cupertino", "type": "GPE"},
            ],
        },
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {
        "entities": [
            {
                "mention": "Apple",
                "type": "ORG",
                "wikidata_qid": "Q312",
                "wikidata_label": "Apple Inc.",
                "wikidata_description": "American technology company",
                "matched_alias": "Apple",
                "match_type": "alias",
                "score": 0.98,
                "candidate_count": 1,
            },
            {
                "mention": "Cupertino",
                "type": "GPE",
                "wikidata_qid": "Q189471",
                "wikidata_label": "Cupertino",
                "wikidata_description": "city in California",
                "matched_alias": "Cupertino",
                "match_type": "label",
                "score": 0.97,
                "candidate_count": 1,
            },
        ]
    }


async def test_ner_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/ner", json={"cybersecurity": True, "linking_mode": "deterministic"})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid NER request payload"}


async def test_ner_endpoint_rejects_invalid_entity_types(app, monkeypatch):
    async def failing_extract_entities(request_model):
        raise UnsupportedEntityTypesError("Unsupported entity types requested: AlienType")

    monkeypatch.setattr("llm_bot.routes.extract_entities", failing_extract_entities)

    test_client = app.test_client()
    response = await test_client.post(
        "/ner",
        json={"text": "APT29 used Mimikatz.", "entity_types": ["GROUP", "AlienType"]},
    )
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Unsupported entity types requested: AlienType"}


async def test_ner_link_endpoint_rejects_invalid_linking_mode(app, monkeypatch):
    async def failing_extract_and_link(request_model):
        raise UnsupportedLinkingModeError("Unsupported linking mode requested: magic. Allowed linking modes: deterministic, llm")

    monkeypatch.setattr("llm_bot.routes.extract_and_link", failing_extract_and_link)

    test_client = app.test_client()
    response = await test_client.post(
        "/ner-link",
        json={"text": "Apple released a new device.", "linking_mode": "magic"},
    )
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Unsupported linking mode requested: magic. Allowed linking modes: deterministic, llm"}


async def test_link_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/link", json={"text": "Apple announced a new device."})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid link request payload"}


async def test_ner_link_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/ner-link", json={"cybersecurity": True})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid NER link request payload"}


@pytest.mark.parametrize(
    "story_fields",
    [
        {"summary": "APT29 targeted Microsoft users in Vienna.", "tags": {"APT29": {"name": "APT29", "tag_type": "APT"}}},
        {"summary": None, "tags": {}},
        {"summary": "", "tags": {}},
        {"tags": {}},
    ],
)
async def test_cluster_endpoint(app, monkeypatch, story_fields):
    client = StubLLMClient(
        {
            "output_text": (
                '{"cluster_ids":{"event_clusters":[[1,2]]},'
                '"cluster_reasons":[{"story_ids":[1,2],"reason":"Same event"}],'
                '"message":"Clustering completed"}'
            )
        }
    )
    monkeypatch.setattr("llm_bot.tasks.cluster.LLMClient", lambda **kwargs: client)

    test_client = app.test_client()
    response = await test_client.post(
        "/cluster",
        json={"stories": [{"id": "s1", **story_fields}, {"id": "s2", **story_fields}]},
    )
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {
        "cluster_ids": {"event_clusters": [["s1", "s2"]]},
        "message": "Clustering completed",
    }
    assert len(client.calls) == 1
    sent_stories = json.loads(client.calls[0]["user_input"])["stories"]
    assert [story["summary"] for story in sent_stories] == [story_fields.get("summary")] * 2


async def test_cluster_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/cluster", json={"stories": []})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid Cluster request payload"}


async def test_entity_relationship_extraction_endpoint(app, monkeypatch):
    async def fake_extract_entity_relationships(request_model):
        assert request_model.text == "APT28 exploited CVE-2025-1234."
        assert request_model.reasoning_effort == "low"
        assert request_model.extraction_schema.entity_types[0].name == "ThreatActor"
        assert request_model.model_dump()["schema"]["entity_types"][0]["name"] == "ThreatActor"
        assert "extraction_schema" not in request_model.model_dump()
        return EntityRelationshipExtractionResponse.model_validate(
            {
                "entities": [
                    {
                        "id": "e1",
                        "type": "ThreatActor",
                        "name": "APT28",
                    }
                ],
                "relations": [],
            }
        )

    monkeypatch.setattr("llm_bot.routes.extract_entity_relationships", fake_extract_entity_relationships)
    test_client = app.test_client()
    response = await test_client.post(
        "/entity-relation-extraction",
        json={
            "text": "APT28 exploited CVE-2025-1234.",
            "schema": {
                "entity_types": [{"name": "ThreatActor", "description": "A named threat actor"}],
                "relation_types": [],
            },
        },
    )

    assert response.status_code == 200
    assert await response.get_json() == {
        "entities": [
            {
                "id": "e1",
                "type": "ThreatActor",
                "name": "APT28",
            }
        ],
        "relations": [],
    }


async def test_entity_relationship_extraction_endpoint_rejects_invalid_schema(app):
    test_client = app.test_client()
    response = await test_client.post(
        "/entity-relation-extraction",
        json={
            "text": "APT28 exploited CVE-2025-1234.",
            "schema": {"entity_types": [], "relation_types": []},
        },
    )

    assert response.status_code == 400
    assert await response.get_json() == {"error": "Invalid entity relationship extraction request payload"}


async def test_graph_query_generation_endpoint(app, monkeypatch):
    async def fake_generate_graph_query(request_model):
        assert request_model.question == "Which organization employs Alice?"
        assert request_model.graph_schema.entity_types[0].name == "Person"
        assert "schema" in request_model.model_dump() and "graph_schema" not in request_model.model_dump()
        return GraphQueryGenerationResponse(names=["alice"], entity_types=["Person"], relationships=[], hops=1)

    monkeypatch.setattr("llm_bot.routes.generate_graph_query", fake_generate_graph_query)
    response = await app.test_client().post(
        "/graph-query-generation",
        json={
            "question": "Which organization employs Alice?",
            "schema": {"entity_types": [{"name": "Person", "description": "A person"}], "relation_types": []},
        },
    )
    assert response.status_code == 200
    assert await response.get_json() == {"names": ["alice"], "entity_types": ["Person"], "relationships": [], "hops": 1}


async def test_graph_query_generation_endpoint_rejects_invalid_payload(app):
    response = await app.test_client().post("/graph-query-generation", json={"question": "List nodes"})
    assert response.status_code == 400
    assert await response.get_json() == {"error": "Invalid graph query generation request payload"}


async def test_graph_query_generation_endpoint_returns_provider_failure(app, monkeypatch):
    async def fail(_request_model):
        raise UpstreamLLMError("provider unavailable")

    monkeypatch.setattr("llm_bot.routes.generate_graph_query", fail)
    response = await app.test_client().post(
        "/graph-query-generation",
        json={
            "question": "List people",
            "schema": {"entity_types": [{"name": "Person", "description": "A person"}], "relation_types": []},
        },
    )
    assert response.status_code == 502
    assert await response.get_json() == {"error": "Failed to generate graph query: provider unavailable"}


async def test_sentiment_endpoint(app, monkeypatch):
    async def fake_analyze_sentiment(request_model):
        assert request_model.text == "The launch was a success."
        assert request_model.include_emotions is False
        return SentimentResponse.model_validate({"sentiment": {"label": "positive", "score": 0.88}})

    monkeypatch.setattr("llm_bot.routes.analyze_sentiment", fake_analyze_sentiment)

    test_client = app.test_client()
    response = await test_client.post("/sentiment", json={"text": "The launch was a success."})
    body = await response.get_json()

    assert response.status_code == 200
    assert body == {"sentiment": {"label": "positive", "score": 0.88}}


async def test_sentiment_endpoint_rejects_invalid_payload(app):
    test_client = app.test_client()

    response = await test_client.post("/sentiment", json={"include_emotions": True})
    body = await response.get_json()

    assert response.status_code == 400
    assert body == {"error": "Invalid sentiment request payload"}
