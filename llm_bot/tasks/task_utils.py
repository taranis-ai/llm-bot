from collections import Counter
from datetime import UTC, datetime
from urllib.parse import urlsplit

from langcodes import Language
from langcodes.tag_parser import LanguageTagError

from llm_bot.config import Config
from llm_bot.schemas import StoryInputNewsItem, StoryRequest


def build_story_input_text(request: StoryRequest) -> str:
    if request.news_items:
        formatted_items = []
        for index, news_item in enumerate(request.news_items, start=1):
            formatted_items.append(
                "\n".join(
                    [
                        f"News item {index}",
                        f"Title: {news_item.title or '-'}",
                        "Content:",
                        news_item.content or "-",
                    ]
                )
            )
        return "\n\n".join(formatted_items)
    return request.text or ""


def resolve_majority_language(news_items: list[StoryInputNewsItem] | None) -> str | None:
    if not news_items:
        return None

    counts: Counter[str] = Counter()
    for news_item in news_items:
        if language := (news_item.language or "").strip():
            counts[language] += 1

    if not counts:
        return None

    return counts.most_common(1)[0][0]


def resolve_language_name(language_code: str) -> str:
    normalized_code = language_code.strip()
    try:
        language_name = Language.get(normalized_code).language_name()
    except (LanguageTagError, ValueError):
        return f'language code "{normalized_code}"'

    if not language_name or language_name.startswith("Unknown language"):
        return f'language code "{normalized_code}"'

    return language_name


def build_output_language_instruction(
    request: StoryRequest,
    *,
    output_name: str,
) -> str:
    if request.language:
        return f"- Write the {output_name} in {resolve_language_name(request.language)}."

    majority_language = resolve_majority_language(request.news_items)
    if majority_language:
        return f"- Write the {output_name} in {resolve_language_name(majority_language)}."

    return f"- Write the {output_name} in the same language as the input text."


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


HOSTLESS_SCHEMES = ("mailto:", "tel:", "urn:", "data:")


def _host(url: str | None, *, bare_host: bool = True) -> str:
    # hostname drops credentials and port; malformed URLs yield no host instead of failing the batch.
    url = url or ""
    if url and "://" not in url and not url.startswith("//"):
        if not bare_host or url.lower().startswith(HOSTLESS_SCHEMES):
            # Relative links ("articles/story") and hostless schemes have no host of their own.
            return ""
        # Bare hosts like "example.org:8080" would otherwise parse as a scheme or path.
        url = f"//{url}"
    try:
        hostname = urlsplit(url).hostname
    except ValueError:
        return ""
    return (hostname or "").removeprefix("www.")


def _published(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        published = datetime.fromisoformat(value)
    except ValueError:
        return None
    if published.tzinfo is None:
        published = published.replace(tzinfo=UTC)
    return published.astimezone(UTC)


def _earliest_first(news_item: dict) -> tuple[bool, datetime]:
    published = _published(news_item.get("published"))
    # Items without a valid publication date sort last.
    return published is None, published or datetime.max.replace(tzinfo=UTC)


def cluster_summary(story: dict) -> str:
    """Describe a story by its earliest news item: title, publication time, source host, and text lead."""
    items = [item for item in story.get("news_items") or [] if isinstance(item, dict)]
    item = min(items, key=_earliest_first, default={})
    title = (item.get("title") or story.get("title") or "")[: Config.CLUSTER_TITLE_CHARS]
    published = _published(item.get("published"))
    host = _host(item.get("link"), bare_host=False) or _host(item.get("source"))
    lead = (item.get("content") or "")[: Config.CLUSTER_LEAD_CHARS]
    return f"Title: {title}\nPublished: {published.strftime('%Y-%m-%d %H:%M') if published else ''}\nSource: {host}\nLead: {lead}"
