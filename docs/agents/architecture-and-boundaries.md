# Architecture And Boundaries

## When To Load

Read this before changing application structure, routes, schemas, prompts, upstream transports, entity linking, configuration, or deployment behavior.

## Repository Map

- `app.py`: minimal ASGI entry point; exposes the application returned by the factory.
- `llm_bot/app.py`: Quart application factory, logging setup, and blueprint registration.
- `llm_bot/routes.py`: HTTP boundary, optional bearer authentication, common validation/error mapping, health/docs/info endpoints, and task dispatch.
- `llm_bot/schemas.py`: Pydantic request, response, lookup, and internal cluster models. This is the runtime source of truth for payload validation.
- `llm_bot/client.py`: asynchronous OpenAI-compatible transport for Responses and Chat Completions APIs; it translates transport and HTTP failures into `UpstreamLLMError`.
- `llm_bot/errors.py`: errors shared by clients and tasks, free of optional dependencies so task modules import without the `inference` extra.
- `llm_bot/decisions_client.py`: independent decisions transport for named choice questions, translating System One and OpenAI formats.
- `llm_bot/lookup_client.py`: asynchronous client for the external entity-candidate lookup service.
- `llm_bot/reasoning.py`: provider-specific reasoning prompt and output normalization.
- `llm_bot/tasks/`: task orchestration, prompt construction, structured-output definitions, parsing, validation, and post-processing.
- `llm_bot/prompts/`: task-specific system prompts loaded at request time.
- `llm_bot/config.py`: environment-backed application settings.
- `llm_bot/openapi3_1.yml`: published OpenAPI 3.1 contract served at `/openapi.yaml`.
- `README.md` and `docs/`: quickstart and user guides for the API, configuration, batch processing, and publishing; `docs/agents/` contains development guidance.
- `tests/`: route, client, schema, prompt-building, parsing, retry, and task orchestration coverage.
- `Containerfile` and `.github/workflows/`: image construction, test, build, and tagged-release automation.

## Request Data Flow

The base package supports prepared extraction, graph planning, and HRAG answering with injected clients. The `inference` extra installs Niquests; `server` includes it. These three tasks share their existing modules and HTTP routes. Extraction defaults to low reasoning; graph-query generation returns a structured plan, never executable query text. Callers own query compilation, authorization, chunking, storage, and relationship verification.

The installed Python library exposes the same async task functions under
`llm_bot.tasks` and Pydantic models under `llm_bot.schemas`. Library callers pass
validated request models directly to tasks, optionally inject clients, and receive
response models or exceptions. No Quart application or HTTP request context is
required. Quart and Granian are available through the optional `server` dependency
extra and are not installed for library-only consumers. Set environment or `.env`
configuration before importing task modules. The content-processing tasks also
expose `prepare_*` functions returning `LLMTask` objects (or `DecisionsTask` for
cybersecurity classification in decisions mode, image captions with alt text, and always for `classify` and `sentiment`). Batch callers serialize
these tasks and later parse correlated provider results without rerunning
inference; see [LLM Task Development](llm-task-development.md#preparing-tasks-for-batch-processing).

```text
HTTP request
  -> Quart route and optional API-key check
  -> Pydantic request model
  -> task builds system/user input and JSON Schema, or choice questions
  -> LLMClient sends Responses/Chat Completions, or DecisionsClient sends decisions
  -> output/reasoning normalization, or probability validation
  -> task parser and Pydantic response validation
  -> serialized JSON response
```

`llm_bot.routes._handle_model_request()` owns the common HTTP behavior: request validation failures and supported client errors are `400`, upstream provider failures are `502` with their message, and unexpected processing failures are logged and returned as a generic `502`. Keep task code independent of Quart request/response objects.

The optional incoming `API_KEY` protects only the LLM-backed POST routes. `/health`, `/info`, `/docs`, and `/openapi.yaml` stay public. The upstream `LLM_API_KEY` and lookup API key are separate credentials.

`/image2text` reads a raw or multipart upload and verifies the image's MIME type,
signature, and size before inference. A multipart request can include `alt_text`.
For nonblank text, `describe_image` asks the text-only decision model whether to
keep it, enhance it with vision, or generate a caption from the image alone.
An accepted caption skips vision. The route returns a generic provider error
because upstream diagnostics can include the image or alt text. `LLMClient` translates an `ImageInput` to the
selected provider's text and image parts. A caption repair keeps the image attached.
The HTTP route and Python callers use `describe_image`. See [image caption batches](../batch-processing.md#image-captions) for prepared tasks.

## Upstream LLM Boundary

`LLMClient` accepts provider-neutral system input, user input, and an optional Responses-style JSON Schema description. It is responsible for translating those into:

- `input`, `text.format`, and `reasoning.effort` for Responses mode
- `messages`, `response_format.json_schema`, and `reasoning_effort` for Chat Completions mode

Provider-specific `thinking_budget_tokens` is forwarded unchanged in either mode. Chat Completions responses are normalized to `output_text` before task parsing, keeping the upstream `usage` unchanged when present. Keep transport translation in the client rather than branching on API mode inside individual tasks.

`DecisionsClient` uses independent `DECISIONS_*` settings and a full endpoint URL.
It translates named `ChoiceQuestion` objects to System One (`state`/question map)
or OpenAI Decisions (`input`/question list), and validates both response formats
into named probability distributions. It rejects missing/extra labels, invalid
probabilities, duplicates, and refusals. `create_decision_response()` returns the
unparsed provider JSON, including `usage`; `create_decision()` parses it. It never applies reasoning profiles or
generative repair. Cybersecurity classification selects it when `DECISIONS_URL`
is set; an explicitly injected client overrides that selection. Fine-grained
classification (`/classify`) and sentiment (`/sentiment`) always use decisions and require `DECISIONS_URL`.
Image captioning requires decisions only when reviewing supplied alt text. A configured provider failure never falls back.

Library callers can inject a dedicated `niquests.AsyncSession` through
`DecisionsClient(session=...)` to reuse connections. The caller owns the session
and closes it in the same event loop after all calls finish. Without injection,
each request owns and closes its session, including on errors and cancellation.
Request headers are supplied per call, without mutating shared session defaults.

`llm_bot.tasks.decision_utils.DecisionsTask` provides the prepared-task methods
for decisions requests. `prepare_cybersec_classification()` returns this type
in decisions mode and retains `LLMTask` for generative mode.
`prepare_classify()` always returns a `DecisionsTask` containing one eight-category
choice question; its request accepts only text, without generative reasoning settings.

`prepare_sentiment()` always returns a `DecisionsTask` with one sentiment question
and, optionally, eight independent emotion yes/no questions. Its parser uses the
winning probability as the score and includes only emotions with probability above
0.5 that satisfy the shared sentiment compatibility map in `schemas.py`.
Legacy sentiment reasoning fields are accepted but ignored.
The sentiment prompt contains shared safety and tone instructions; sentiment
label rules live in the choice descriptions, and emotion-specific instructions
and descriptions are added only to the emotion questions.
Labels are positive, negative, and neutral by default. With `include_mixed`, mixed requires substantial
positive and negative sentiment together and permits all eight emotions; neutral
also covers mixed tone when the fourth label is disabled. Sentiment and emotions describe expressed
tone, not the harmfulness or benefit of the reported event.

`llm_bot.tasks.llm_utils.create_and_parse_response()` applies the configured reasoning profile, makes the request, and retries exactly once when JSON decoding, Pydantic validation, or an `InvalidLLMOutputError` rejects model output. The retry includes the invalid output and validation error. Do not add independent retry loops to tasks without an explicit contract change.

## Task Boundaries

Each primary task module generally owns:

- loading its prompt
- constructing system and user messages
- defining the requested JSON Schema
- parsing and validating model output
- creating or accepting an injectable client

Shared output extraction, noisy-JSON recovery, reasoning handling, and repair live in `llm_utils.py` and `reasoning.py`. Shared story formatting, language selection, and truncation live in `task_utils.py`. NER cleanup lives in `ner_postprocessing.py`. After the common repair attempt fails, NER may recover complete, schema-valid entity pairs from a truncated JSON object while discarding its incomplete suffix. Clustering may likewise patch the repaired output (drop unknown IDs, keep duplicates in their first cluster, add missing stories as singletons) unless `CLUSTER_RECOVER_INVALID_OUTPUT` is disabled; via `LLMTask.recover_initial_response` it falls back to patching the first output when the repair request fails or its output is unusable. NER does not use this fallback. Reuse these boundaries rather than duplicating their behavior.

Prompts, JSON Schema definitions, and Pydantic response models form one contract. Change and test them together. Never trust structured-output support alone: all model output must still pass local parsing and Pydantic/task-specific validation.

## Entity Linking

NER extraction and Wikidata linking are intentionally separable:

- `/ner` extracts mention-to-type mappings.
- `/link` links caller-provided mentions and types.
- `/ner-link` composes extraction followed by linking.

An empty NER result returns an empty linked-entity list immediately. It does not
need a lookup or an LLM disambiguation request.

The lookup service supplies candidates. Deterministic mode selects the first candidate. LLM mode may choose only a QID from the supplied candidate set and falls back to unresolved entities if batch selection fails. Keep lookup concerns in `LookupClient`/`entity_linking.py`, and do not allow model-generated QIDs that were absent from lookup results.

## Configuration And Runtime State

`Config` is a module-level `Settings` instance created during import. Code reads it directly, and tests commonly monkeypatch its attributes. New configuration should have a safe default and should not cause network access or secret validation at import time.

The service is stateless: it has no database or queue. Its external state boundaries are the LLM provider and, for linking, the lookup service.
`embedding_client.py` builds OpenAI-compatible single/batch requests and validates finite nonzero vectors, dimensions, and batch indices. Its build/parse methods have no HTTP dependency; async methods lazily load Niquests from the inference extra. `/embed` uses independent `EMBEDDING_*` settings. The calling application owns chunking, scheduling, vector storage, and search.

## Contract Invariants

- Entity extraction and graph query requests use Python attributes `extraction_schema` and `graph_schema`, aliased to `schema` for input and default serialization. Keep the JSON key unchanged and avoid shadowing Pydantic methods.
- Request models forbid unknown fields unless a schema explicitly documents tolerance; cluster story/tag input intentionally permits extra upstream fields.
- `StoryRequest` holds the shared title/summary input validation; `NerLinkRequest` extends `NerRequest` with linking options.
- Response models generally forbid unknown fields and serialize aliases where required, such as `non-cybersecurity`.
- Trailing slashes are accepted because the Quart URL map disables strict slashes.
- Story IDs are remapped to compact integer IDs for clustering. Membership is validated on those integers, so repair errors name the numbers the model saw; every input story must appear exactly once unless the documented recovery applies. `cluster_reasons` are requested but neither validated nor returned.
- Clustering uses only story summaries and tags. Summaries may be omitted, null, or empty; non-null summaries are truncated to `CLUSTER_MAX_CONTENT_CHARS_PER_STORY`. Extra story fields, including news items and titles, are not sent to the model.
- Summary input and output are bounded by configuration. Title input is bounded, but overlong model titles are not truncated by the service.
- Reasoning content is diagnostic output and must be stripped before JSON parsing when configured.
