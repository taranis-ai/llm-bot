# Configuration

[Back to README](../README.md)

Copy [`.env.example`](../.env.example) to `.env`, then configure the values below.
For Python library use, set configuration before importing task modules.

## LLM connection

- `LLM_BASE_URL`
- `LLM_API_KEY`
- `LLM_MODEL` (optional if your OpenAI-compatible backend provides a default model)
- `LLM_API_MODE`: `responses` (default) or `chat_completions`

## Image captioning

The **Captioning API** setting on the Image2Text bot in Taranis Admin selects the provider.

- **llm-bot** (`llm_bot`) uses the Python library to send images to a vision-capable
  endpoint. Select an endpoint on the bot or inherit the **Image descriptions**
  assignment or shared default. The endpoint's processing mode controls realtime
  or OpenRouter batch execution.
- **Media Miner API** (`media_miner`, the default) sends images to AIT Media
  Intelligence using the bot's Media Miner username and password.

Run the bot on an image that lacks a description and check the caption in Assess.
[Taranis Image2Text guide](https://github.com/taranis-ai/taranis-ai/blob/a4bce49c6df5e527610077eb7db6c69b13acf3c2/docs/osint-sources.md#news-item-images)

For clients calling **`POST /image2text`**, configure the service's `LLM_*` connection with a
vision-capable model that supports image input and structured JSON output.
The provider schema requires one `description` string. The service validates caption length and rejects NUL characters locally.
Both `responses` and `chat_completions` support inline images. Set `API_KEY`
to require authentication. If callers supply nonblank `alt_text`, configure
the independent decisions connection below. It receives only the supplied text.

When deploying, pull the published service image, restart it, and verify `/health`.
Check a raw image upload for a generated caption. If using alt text review, also
send a multipart upload with a descriptive caption and check that its wording is
preserved. To roll back, switch clients to raw uploads and restore the previous
service image. See the [upload examples](api.md#post-image2text).

## Embedding connection

- `EMBEDDING_BASE_URL`: OpenAI-compatible base URL; the client appends `/embeddings`
- `EMBEDDING_API_KEY`: independent bearer token, never inherited from `LLM_API_KEY`
- `EMBEDDING_MODEL`: optional when the provider supplies a default
- `EMBEDDING_TIMEOUT`: request timeout in seconds, default `120`

Python callers can supply these values explicitly to `EmbeddingClient`.
An explicit empty API key disables authorization. The service's `/embed` route
uses this connection; `/info` reports only URL-configured status, model, and timeout.

## Decisions connection

`/classify` and `/sentiment` require `DECISIONS_URL` for every request.
`/image2text` requires it only when the caller supplies nonblank alt text.
A request that needs a decision returns `502` if the URL is missing or the
decision fails. `/cybersec-classification` uses the independent decision model
when the URL is configured and uses the generative LLM when it is empty.

- `DECISIONS_URL`: **full endpoint URL**, including its path; no path is appended
- `DECISIONS_API_KEY`: separate bearer token; never inherited from `LLM_API_KEY`
- `DECISIONS_MODEL`: decision-capable model ID; optional only when the server supplies a default
- `DECISIONS_API_MODE`: `systemone` (default) or `openai`; invalid values are rejected
- `DECISIONS_TIMEOUT`: request timeout in seconds, default `120`

| Provider | `DECISIONS_URL` example | `DECISIONS_API_MODE` | Model example |
| --- | --- | --- | --- |
| OpenRouter | `https://openrouter.ai/api/alpha/decisions` | `systemone` | `typesafe/jev-1.13` |
| llama.cpp | `http://localhost:8081/v1/systemone` | `systemone` | Loaded decision model ID |
| vLLM System One | `http://localhost:8000/v1/systemone` | `systemone` | Served decision-capable model ID |
| OpenAI-compatible Decisions, including vLLM | `http://localhost:8000/v1/decisions` | `openai` | Served model ID |

The two formats have different request and response shapes. See the
[OpenRouter reference](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request),
[vLLM reference](https://docs.vllm.ai/en/latest/models/structured_decisions_models/),
[llama.cpp guide](https://huggingface.co/blog/ggml-org/decision-models-in-llamacpp),
and [OpenAI reference](https://developers.openai.com/api/reference/resources/decisions/methods/create).
This client currently supports named choice questions with string labels.

`/cybersec-classification` asks one choice question with the labels `cybersecurity`
and `non-cybersecurity`. `/classify` asks one `category` question with the eight
labels defined in the [API reference](api.md#post-classify).
Both classification endpoints return the provider's probabilities without rounding
or renormalizing. Labels must match exactly, probabilities must be finite numbers
in `[0, 1]`, and their sum must be one within `0.00001`. Duplicate JSON keys,
question names, or choice values are rejected. Invalid output and refusals
fail with `502` without a generative repair request. Reasoning profiles,
`reasoning_effort`, and `thinking_budget_tokens` do not apply in decisions mode.

`/sentiment` asks one three-label (`positive`, `negative`, `neutral`) question
and returns its winning label and probability. Set `include_mixed: true` to
add a fourth label. With `include_emotions: true`, it adds eight independent
yes/no questions to the same request. Emotions need a `yes` probability above
`0.5` and must be compatible with the selected sentiment. The same probability
validation applies to every question; missing emotion answers fail the request.
Sentiment always uses decisions, including when legacy reasoning fields are supplied.
The fourth label applies when the text expresses substantial positive and negative
sentiment together. All eight emotions are compatible with `mixed`.

For a manual OpenRouter check, export the connection before starting the service
or importing the library:

```bash
export DECISIONS_URL=https://openrouter.ai/api/alpha/decisions
export DECISIONS_MODEL=typesafe/jev-1.13
export DECISIONS_API_MODE=systemone
export DECISIONS_API_KEY="$OPENROUTER_TOKEN"
```

Then POST `{"text":"A ransomware campaign targeted hospitals."}` to
`/cybersec-classification`. `OPENROUTER_TOKEN` is only a convenient shell source
for the key; the application reads `DECISIONS_API_KEY`. Automated tests mock the
transport and require no token or live provider. `/info` reports the decisions
model, mode, timeout, and whether the URL is configured; it omits the URL and key.

For rollout, set these variables, pull the latest published service image, and
restart the service. Verify `/health`, check `/info` for `/classify` and
`decisions_url_configured: true`, then submit a classification request and check
that all eight probabilities are present and sum to one. `/health` alone does
not test provider readiness. Also verify `/sentiment` with and without
`include_emotions: true`: check the label, score, and optional compatible emotions.
Keep the previous image reference for rollback.
Before enabling `include_mixed` in a consumer, verify it can store, display,
and aggregate the fourth label. Test a mixed-tone request with emotions enabled.
Use the original request options to parse saved results. When rolling back to
a service version that predates `include_mixed`, remove the field from requests
before restoring the previous image.

### Reusing decisions connections

Library callers processing multiple articles can reuse HTTP connections by
passing a dedicated `niquests.AsyncSession` to `DecisionsClient`. Create, use,
and close the session within the same event loop. The caller owns its lifetime,
including cleanup after errors or cancellation; the client never closes an
injected session. Pass the same client to sentiment, classification, or other
decisions tasks:

```python
from niquests import AsyncSession

from llm_bot.decisions_client import DecisionsClient
from llm_bot.schemas import SentimentRequest
from llm_bot.tasks.sentiment import analyze_sentiment


async def analyze_articles(texts: list[str]):
    async with AsyncSession() as session:
        client = DecisionsClient(session=session)
        return [await analyze_sentiment(SentimentRequest(text=text), client=client) for text in texts]
```

Request headers and credentials are supplied per call without changing the
session's defaults. Use a session dedicated to this provider, without unrelated
authentication defaults. Without `session=`, calls retain automatic per-request
cleanup. The HTTP service retains this default; no deployment settings change.

## Other optional settings

- `API_KEY`: protects incoming requests to the task endpoints
- `LLM_TIMEOUT`
- `LLM_REASONING_PROFILE`: use `none`, `ministral`, or `gemma`
- `LLM_STRIP_REASONING_OUTPUT`: strip `[THINK]...[/THINK]` blocks before parsing model output
- `LLM_PARSE_REASONING_AS_OUTPUT`: use structured reasoning text as fallback output when a provider emits no final message
- `gemma` reasoning is enabled by prefixing the system prompt with `<|think|>` and the service strips Gemma thought-channel output before parsing when output stripping is enabled
- `LOOKUP_BASE_URL`
- `LOOKUP_API_KEY`
- `LOOKUP_DEFAULT_LANGUAGE`
- `LOOKUP_CANDIDATE_LIMIT`
- `NER_LINKING_ENABLED`
- `NER_LINKING_MODE`: use `deterministic` or `llm`
- `SUMMARY_MAX_INPUT_CHARS`
- `CLUSTER_MAX_CONTENT_CHARS_PER_STORY`: maximum summary characters sent to the model per story when clustering (default: `800`)
- `CLUSTER_TITLE_CHARS`: title characters kept when the cluster text is built from `news_items` (default: `300`)
- `CLUSTER_LEAD_CHARS`: content lead characters kept when the cluster text is built from `news_items` (default: `100`)
- `CLUSTER_RECOVER_INVALID_OUTPUT`: when clustering output is still invalid after the repair attempt, patch it instead of failing (default: `true`); see [`POST /cluster`](api.md#post-cluster)
