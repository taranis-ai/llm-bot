import json
import logging
from pathlib import Path

import pytest

from llm_bot.client import UpstreamLLMError
from llm_bot.schemas import ClusterRequest, ClusterResponse
from llm_bot.tasks.cluster import (
    build_cluster_messages,
    build_story_id_map,
    cluster_stories,
    parse_cluster_response,
    recover_cluster_response,
)
from llm_bot.tasks.llm_utils import InvalidLLMOutputError
from tests.test_helpers import StubLLMClient


def test_build_cluster_messages_builds_summary_from_news_items(monkeypatch):
    monkeypatch.setattr("llm_bot.tasks.cluster.Config.CLUSTER_MAX_CONTENT_CHARS_PER_STORY", 30)
    request = ClusterRequest.model_validate(
        {
            "stories": [
                {
                    "id": "existing-story",
                    "title": "Canonical cluster title",
                    "summary": "Story summary about phishing against Microsoft accounts.",
                    "tags": {
                        "APT29": {"name": "APT29", "tag_type": "GROUP"},
                        "Microsoft": {"tag_type": "ORG"},
                    },
                    "news_items": [
                        {
                            "title": "Initial report",
                            "content": "First item content about phishing against Microsoft accounts.",
                            "language": "en",
                        },
                        {
                            "title": "Follow-up report",
                            "content": "Second item confirms Vienna scope and mentions Mimikatz usage.",
                            "language": "de",
                        },
                    ],
                }
            ]
        }
    )

    system_message, user_message = build_cluster_messages(request)
    payload = json.loads(user_message["content"])

    assert "Use only the provided summaries and tags." in system_message["content"]
    assert "Multiple advisories for the same product that are published together as one batch" in system_message["content"]
    assert payload == {
        "stories": [
            {
                "id": 1,
                "tags": {"APT29": "GROUP", "Microsoft": "ORG"},
                "summary": "Title: Initial report\nPublish…",
            }
        ]
    }


STORY_ID_MAP = {1: "s1", 2: "s2", 3: "s3"}
INVALID_OUTPUTS = json.loads((Path(__file__).parent / "fixtures" / "cluster_invalid_outputs.json").read_text(encoding="utf-8"))


OMIT = object()


def output(event_clusters, cluster_reasons=OMIT) -> dict[str, str]:
    data = {"cluster_ids": {"event_clusters": event_clusters}, "message": "Clustering completed"}
    if cluster_reasons is not OMIT:
        data["cluster_reasons"] = cluster_reasons
    return {"output_text": json.dumps(data)}


def stories(count: int) -> ClusterRequest:
    return ClusterRequest.model_validate({"stories": [{"id": f"s{index}", "tags": {}} for index in range(1, count + 1)]})


def test_parse_cluster_response_from_output_text():
    response = parse_cluster_response(
        output([[1, 2], [3]], [{"story_ids": [1, 2], "reason": "Same event"}]),
        story_id_map=STORY_ID_MAP,
    )

    assert response == ClusterResponse.model_validate(
        {
            "cluster_ids": {"event_clusters": [["s1", "s2"], ["s3"]]},
            "message": "Clustering completed",
        }
    )


@pytest.mark.parametrize(
    "cluster_reasons",
    [
        OMIT,
        [],
        [{"story_ids": [2, 3], "reason": "Reason for a cluster that was not returned"}],
        [{"story_ids": [3], "reason": "Singleton reason"}, {"story_ids": [9, 10]}],
        None,
        "Same event",
        {"story_ids": [1, 2], "reason": "Same event"},
    ],
    ids=["missing", "empty", "unmatched", "malformed", "null", "string", "object"],
)
def test_parse_cluster_response_tolerates_cluster_reasons(cluster_reasons):
    response = parse_cluster_response(output([[1, 2], [3]], cluster_reasons), story_id_map=STORY_ID_MAP)

    assert response.cluster_ids.event_clusters == [["s1", "s2"], ["s3"]]


@pytest.mark.parametrize(
    ("event_clusters", "message"),
    [
        ([[1, 2]], "Missing story IDs in cluster output: 3"),
        ([[1, 4], [2, 3]], "Unexpected story IDs in cluster output: 4"),
        ([[1, 2], [2, 3]], "Duplicate story IDs in cluster output: 2"),
        (
            [[1, 1], [5, 6, 8]],
            (
                "Duplicate story IDs in cluster output: 1; Missing story IDs in cluster output: 2-3; "
                "Unexpected story IDs in cluster output: 5-6, 8"
            ),
        ),
    ],
)
def test_parse_cluster_response_reports_prompt_story_numbers(event_clusters, message):
    with pytest.raises(InvalidLLMOutputError) as error:
        parse_cluster_response(output(event_clusters), story_id_map=STORY_ID_MAP)

    assert str(error.value) == message


@pytest.mark.parametrize(
    ("fixture", "message"),
    [
        ("testtag_v2a_serie_lead200_r1", "Missing story IDs in cluster output: 59-226"),
        ("testtag_v2a_serie_lead100_r1", "Missing story IDs in cluster output: 65-224"),
    ],
)
def test_parse_cluster_response_reports_skipped_block_from_real_output(fixture, message):
    case = INVALID_OUTPUTS[fixture]
    request = stories(case["story_count"])

    with pytest.raises(InvalidLLMOutputError) as error:
        parse_cluster_response(output(case["first_response"]), story_id_map=build_story_id_map(request.stories))

    assert str(error.value) == message


def test_recover_cluster_response_patches_invalid_output(caplog):
    with caplog.at_level(logging.WARNING, logger="llm_bot"):
        response = recover_cluster_response(output([[1, 4, 2], [2]]), story_id_map=STORY_ID_MAP)

    assert response.cluster_ids.event_clusters == [["s1", "s2"], ["s3"]]
    assert "cluster recovery: 1/3 story IDs filled as singletons, 1 unknown IDs dropped, 1 duplicate IDs dropped" in caplog.text


def test_parse_cluster_response_reports_empty_output_as_missing():
    with pytest.raises(InvalidLLMOutputError, match="^Missing story IDs in cluster output: 1-3$"):
        parse_cluster_response(output([]), story_id_map=STORY_ID_MAP)


def test_recover_cluster_response_fills_empty_output_with_singletons():
    response = recover_cluster_response(output([]), story_id_map=STORY_ID_MAP)

    assert response.cluster_ids.event_clusters == [["s1"], ["s2"], ["s3"]]


def test_recover_cluster_response_rejects_unparseable_output():
    with pytest.raises(json.JSONDecodeError):
        recover_cluster_response({"output_text": "not json"}, story_id_map=STORY_ID_MAP)


@pytest.mark.asyncio
async def test_cluster_repair_receives_story_numbers_and_recovery_keeps_valid_clusters():
    case = INVALID_OUTPUTS["testtag_v2a_serie_lead200_r1"]
    request = stories(case["story_count"])
    client = StubLLMClient([output(case["first_response"]), output(case["repair_response"])])

    response = await cluster_stories(request, client=client)

    assert len(client.calls) == 2
    assert json.loads(client.calls[1]["user_input"])["validation_error"] == "Missing story IDs in cluster output: 59-226"
    returned_ids = [story_id for cluster in response.cluster_ids.event_clusters for story_id in cluster]
    assert sorted(returned_ids) == sorted(story.id for story in request.stories)
    repair_clusters = [cluster for cluster in case["repair_response"] if len(cluster) > 1 and 265 not in cluster]
    assert all([f"s{story_id}" for story_id in cluster] in response.cluster_ids.event_clusters for cluster in repair_clusters)


@pytest.mark.asyncio
async def test_cluster_recovery_fills_missing_story_ids_after_failed_repair():
    case = INVALID_OUTPUTS["testtag_v2a_serie_lead100_r1"]
    request = stories(case["story_count"])
    client = StubLLMClient([output(case["first_response"]), output(case["first_response"])])

    response = await cluster_stories(request, client=client)

    multi_clusters = [cluster for cluster in case["first_response"] if len(cluster) > 1]
    assert [cluster for cluster in response.cluster_ids.event_clusters if len(cluster) > 1] == [
        [f"s{story_id}" for story_id in cluster] for cluster in multi_clusters
    ]
    assert response.cluster_ids.event_clusters[-160:] == [[f"s{story_id}"] for story_id in range(65, 225)]


class FailingRepairClient(StubLLMClient):
    async def create_response(self, system_input: str, user_input: str, response_format=None):
        response = await super().create_response(system_input, user_input, response_format)
        if len(self.calls) == 2:
            raise UpstreamLLMError("provider unavailable")
        return response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client",
    [
        StubLLMClient([output([[1, 2]]), {"output_text": '{"cluster_ids": '}]),
        StubLLMClient([output([[1, 2]]), {"output_text": '{"cluster_ids": {"event_clusters": "broken"}}'}]),
        FailingRepairClient([output([[1, 2]]), None]),
    ],
    ids=["repair-invalid-json", "repair-schema-error", "repair-api-error"],
)
async def test_cluster_recovery_falls_back_to_initial_output(client):
    response = await cluster_stories(stories(3), client=client)

    assert len(client.calls) == 2
    assert response.cluster_ids.event_clusters == [["s1", "s2"], ["s3"]]


@pytest.mark.asyncio
async def test_cluster_fails_when_initial_and_repair_outputs_are_unusable():
    client = StubLLMClient([{"output_text": "not json"}, {"output_text": "still not json"}])

    with pytest.raises(json.JSONDecodeError):
        await cluster_stories(stories(3), client=client)


@pytest.mark.asyncio
async def test_cluster_recovery_can_be_disabled(monkeypatch):
    monkeypatch.setattr("llm_bot.tasks.cluster.Config.CLUSTER_RECOVER_INVALID_OUTPUT", False)
    client = StubLLMClient([output([[1, 2]]), output([[1, 2]])])

    with pytest.raises(InvalidLLMOutputError, match="Missing story IDs in cluster output: 3"):
        await cluster_stories(stories(3), client=client)


@pytest.mark.asyncio
async def test_cluster_stories_sends_reduced_story_representation():
    client = StubLLMClient(
        {
            "output_text": (
                '{"cluster_ids":{"event_clusters":[[1,2]]},'
                '"cluster_reasons":[{"story_ids":[1,2],"reason":"Same event"}],'
                '"message":"Clustering completed"}'
            )
        }
    )
    request = ClusterRequest.model_validate(
        {
            "stories": [
                {
                    "id": "s1",
                    "tags": {"APT29": {"name": "APT29", "tag_type": "GROUP"}},
                    "summary": "APT29 targeted Microsoft users in Vienna.",
                },
                {
                    "id": "s2",
                    "tags": {"Vienna": {"tag_type": "GPE"}},
                    "summary": "Users in Vienna were targeted in an APT29 campaign.",
                },
            ]
        }
    )

    response = await cluster_stories(request, client=client)

    assert response == ClusterResponse.model_validate(
        {
            "cluster_ids": {"event_clusters": [["s1", "s2"]]},
            "message": "Clustering completed",
        }
    )
    assert len(client.calls) == 1
    assert json.loads(client.calls[0]["user_input"]) == {
        "stories": [
            {"id": 1, "tags": {"APT29": "GROUP"}, "summary": "APT29 targeted Microsoft users in Vienna."},
            {"id": 2, "tags": {"Vienna": "GPE"}, "summary": "Users in Vienna were targeted in an APT29 campaign."},
        ]
    }
