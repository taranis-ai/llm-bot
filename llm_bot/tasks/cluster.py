import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from llm_bot.client import LLMClient
from llm_bot.config import Config
from llm_bot.log import logger
from llm_bot.schemas import (
    ClusterIds,
    ClusterRequest,
    ClusterResponse,
    LLMClusterResponse,
    StoryClusterItem,
    StoryTag,
)
from llm_bot.tasks.llm_utils import (
    InvalidLLMOutputError,
    LLMTask,
    get_output_text,
    loads_json_output,
)
from llm_bot.tasks.task_utils import cluster_summary, truncate_text

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "cluster.txt"


def load_cluster_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def serialize_story_tags(tags: dict[str, StoryTag]) -> dict[str, str]:
    return {name: tag.tag_type for name, tag in sorted(tags.items())}


def build_llm_story(story: StoryClusterItem, llm_story_id: int) -> dict[str, object]:
    summary = cluster_summary(story.model_dump()) if story.news_items else story.summary
    return {
        "id": llm_story_id,
        "tags": serialize_story_tags(story.tags),
        "summary": truncate_text(summary, Config.CLUSTER_MAX_CONTENT_CHARS_PER_STORY) if summary is not None else None,
    }


def build_story_id_map(stories: list[StoryClusterItem]) -> dict[int, str]:
    return {index: story.id for index, story in enumerate(stories, start=1)}


def build_cluster_messages(request: ClusterRequest) -> list[dict[str, str]]:
    user_payload = {"stories": [build_llm_story(story, llm_story_id) for llm_story_id, story in enumerate(request.stories, start=1)]}
    return [
        {"role": "system", "content": load_cluster_prompt()},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=True)},
    ]


def format_story_id_ranges(story_ids: Iterable[int]) -> str:
    """Format prompt story numbers compactly, for example ``[1, 2, 3, 7]`` as ``"1-3, 7"``."""
    ranges: list[list[int]] = []
    for story_id in sorted(set(story_ids)):
        if ranges and story_id == ranges[-1][1] + 1:
            ranges[-1][1] = story_id
        else:
            ranges.append([story_id, story_id])
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in ranges)


def validate_llm_cluster_ids(event_clusters: list[list[int]], story_id_map: dict[int, str]) -> None:
    """Require every prompt story number exactly once; report problems with the numbers the model saw."""
    assigned_story_ids = [story_id for cluster in event_clusters for story_id in cluster]
    counts = Counter(assigned_story_ids)
    problems = []
    if duplicate_ids := [story_id for story_id, count in counts.items() if count > 1]:
        problems.append(f"Duplicate story IDs in cluster output: {format_story_id_ranges(duplicate_ids)}")
    if missing_ids := story_id_map.keys() - counts.keys():
        problems.append(f"Missing story IDs in cluster output: {format_story_id_ranges(missing_ids)}")
    if unknown_ids := counts.keys() - story_id_map.keys():
        problems.append(f"Unexpected story IDs in cluster output: {format_story_id_ranges(unknown_ids)}")
    if problems:
        raise InvalidLLMOutputError("; ".join(problems))


def remap_event_clusters(event_clusters: list[list[int]], story_id_map: dict[int, str]) -> ClusterIds:
    return ClusterIds(event_clusters=[[story_id_map[story_id] for story_id in cluster] for cluster in event_clusters])


def load_llm_cluster_response(response_data: dict[str, Any]) -> LLMClusterResponse:
    output_text = get_output_text(response_data)
    logger.debug("Raw cluster output: %s", output_text)
    return LLMClusterResponse.model_validate(loads_json_output(output_text))


def parse_cluster_response(response_data: dict[str, Any], *, story_id_map: dict[int, str]) -> ClusterResponse:
    response = load_llm_cluster_response(response_data)
    event_clusters = response.cluster_ids.event_clusters
    validate_llm_cluster_ids(event_clusters, story_id_map)
    # cluster_reasons are requested from the model but not returned, so they are not validated.
    return ClusterResponse(cluster_ids=remap_event_clusters(event_clusters, story_id_map), message=response.message)


def recover_cluster_response(response_data: dict[str, Any], *, story_id_map: dict[int, str]) -> ClusterResponse:
    """Patch an invalid final cluster output instead of discarding the whole run.

    Unknown story numbers are dropped, a duplicated story stays in its first cluster, and every missing
    story is returned as a singleton cluster.
    """
    response = load_llm_cluster_response(response_data)
    seen: set[int] = set()
    event_clusters: list[list[int]] = []
    unknown_count = duplicate_count = 0
    for cluster in response.cluster_ids.event_clusters:
        kept: list[int] = []
        for story_id in cluster:
            if story_id not in story_id_map:
                unknown_count += 1
            elif story_id in seen:
                duplicate_count += 1
            else:
                seen.add(story_id)
                kept.append(story_id)
        if kept:
            event_clusters.append(kept)
    missing_ids = [story_id for story_id in story_id_map if story_id not in seen]
    event_clusters.extend([story_id] for story_id in missing_ids)
    logger.warning(
        "cluster recovery: %d/%d story IDs filled as singletons, %d unknown IDs dropped, %d duplicate IDs dropped",
        len(missing_ids),
        len(story_id_map),
        unknown_count,
        duplicate_count,
    )
    return ClusterResponse(cluster_ids=remap_event_clusters(event_clusters, story_id_map), message=response.message)


def get_cluster_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": "cluster_response",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["cluster_ids", "cluster_reasons", "message"],
            "properties": {
                "cluster_ids": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["event_clusters"],
                    "properties": {
                        "event_clusters": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {"type": "integer"},
                            },
                        }
                    },
                },
                "cluster_reasons": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["story_ids", "reason"],
                        "properties": {
                            "story_ids": {
                                "type": "array",
                                "minItems": 2,
                                "items": {"type": "integer"},
                            },
                            "reason": {
                                "type": "string",
                                "minLength": 1,
                            },
                        },
                    },
                },
                "message": {
                    "type": "string",
                    "minLength": 1,
                },
            },
        },
    }


def prepare_cluster(request: ClusterRequest) -> LLMTask[ClusterResponse]:
    story_id_map = build_story_id_map(request.stories)
    system_message, user_message = build_cluster_messages(request)
    return LLMTask(
        task_name="cluster",
        reasoning_effort=request.reasoning_effort,
        thinking_budget_tokens=request.thinking_budget_tokens,
        user_input=user_message["content"],
        system_input=system_message["content"],
        response_format=get_cluster_response_format(),
        parse_response=lambda response_data: parse_cluster_response(response_data, story_id_map=story_id_map),
        recover_response=(
            (lambda response_data: recover_cluster_response(response_data, story_id_map=story_id_map))
            if Config.CLUSTER_RECOVER_INVALID_OUTPUT
            else None
        ),
        recover_initial_response=Config.CLUSTER_RECOVER_INVALID_OUTPUT,
    )


async def cluster_stories(request: ClusterRequest, client: LLMClient | None = None) -> ClusterResponse:
    llm_client = client or LLMClient(
        reasoning_effort=request.reasoning_effort,
        thinking_budget_tokens=request.thinking_budget_tokens,
    )
    return await prepare_cluster(request).run(llm_client)
