import pytest
from pydantic import ValidationError

from llm_bot.schemas import StoryClusterItem
from llm_bot.tasks.cluster import build_llm_story
from llm_bot.tasks.task_utils import _host, cluster_summary


def test_cluster_summary_uses_earliest_item_and_source_fallback():
    story = {
        "title": "Story title",
        "news_items": [
            {"title": "Undated", "published": "not a date", "link": "https://undated.example"},
            {"title": "Same minute, later", "published": "2023-08-01T21:30:59+00:00", "link": "https://later.example"},
            {
                "title": "Same minute, earlier",
                "published": "2023-08-01T21:30:01+00:00",
                "link": "https://[malformed.example",
                "source": "https://reader:secret@www.Feed.example:8443/rss",
                "content": "Lead text",
            },
        ],
    }

    assert cluster_summary(story) == ("Title: Same minute, earlier\nPublished: 2023-08-01 21:30\nSource: feed.example\nLead: Lead text")


def test_cluster_summary_falls_back_to_source_for_relative_links():
    story = {"news_items": [{"title": "Relative", "link": "articles/story", "source": "https://feed.example/rss"}]}

    assert cluster_summary(story) == "Title: Relative\nPublished: \nSource: feed.example\nLead: "


def test_cluster_summary_keeps_all_fields_for_long_titles():
    story = {
        "news_items": [{"title": "T" * 800, "published": "2023-08-01T21:30:00+00:00", "link": "https://example.org/a", "content": "L" * 200}]
    }

    summary = cluster_summary(story)
    assert len(summary) < 800
    assert summary.endswith("\nPublished: 2023-08-01 21:30\nSource: example.org\nLead: " + "L" * 100)


@pytest.mark.parametrize(
    "url, expected",
    [
        ("example.org", "example.org"),
        ("www.Example.org/rss", "example.org"),
        ("example.org:8080", "example.org"),
        ("reader:secret@feed.example:8443", "feed.example"),
        ("https://reader:secret@feed.example:8443/rss", "feed.example"),
        ("mailto:editor@example.org", ""),
        ("MAILTO:editor@example.org", ""),
        ("https://[malformed.example", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_host_handles_bare_domains(url, expected):
    assert _host(url) == expected


def test_build_llm_story_prefers_news_items_over_summary():
    story = StoryClusterItem.model_validate(
        {
            "id": "s1",
            "tags": {},
            "summary": "old caller summary",
            "news_items": [
                {"title": "From item", "published": "2023-08-01T21:30:00+00:00", "link": "https://example.org/a", "content": "Lead"}
            ],
        }
    )

    assert build_llm_story(story, 1)["summary"] == "Title: From item\nPublished: 2023-08-01 21:30\nSource: example.org\nLead: Lead"


@pytest.mark.parametrize("news_items", [None, []])
def test_build_llm_story_keeps_summary_without_news_items(news_items):
    story = StoryClusterItem.model_validate({"id": "s1", "tags": {}, "summary": "caller summary", "news_items": news_items})

    assert build_llm_story(story, 1)["summary"] == "caller summary"


@pytest.mark.parametrize("field, value", [("published", 1735689600), ("title", 42), ("source", {"url": "https://x.example"})])
def test_story_cluster_item_rejects_non_string_news_item_fields(field, value):
    with pytest.raises(ValidationError):
        StoryClusterItem.model_validate({"id": "s1", "tags": {}, "news_items": [{field: value}]})


def test_story_cluster_item_keeps_extra_news_item_fields():
    story = StoryClusterItem.model_validate({"id": "s1", "tags": {}, "news_items": [{"title": "T", "hash": "abc", "tags": []}]})

    assert story.model_dump()["news_items"][0]["hash"] == "abc"


def test_build_llm_story_uses_story_title_when_earliest_item_has_none():
    item = {"title": "", "published": "2023-08-01T21:30:00+00:00", "link": "https://example.org/a", "content": "Lead"}
    with_title = StoryClusterItem.model_validate({"id": "s1", "tags": {}, "title": "Fallback", "news_items": [item]})
    without_title = StoryClusterItem.model_validate({"id": "s1", "tags": {}, "news_items": [item]})

    assert build_llm_story(with_title, 1)["summary"] == "Title: Fallback\nPublished: 2023-08-01 21:30\nSource: example.org\nLead: Lead"
    assert build_llm_story(without_title, 1)["summary"].startswith("Title: \nPublished:")
