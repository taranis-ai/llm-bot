from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    DEBUG: bool = False
    API_KEY: str = ""

    PACKAGE_NAME: str = "llm_bot"

    LLM_BASE_URL: str = ""
    LLM_API_KEY: str = ""
    LLM_MODEL: str = ""
    LLM_API_MODE: str = "responses"
    LLM_TIMEOUT: int = 120
    LLM_REASONING_PROFILE: str = "none"
    LLM_STRIP_REASONING_OUTPUT: bool = True
    LLM_PARSE_REASONING_AS_OUTPUT: bool = False
    DECISIONS_URL: str = ""
    DECISIONS_API_KEY: str = ""
    DECISIONS_MODEL: str = ""
    DECISIONS_API_MODE: Literal["systemone", "openai"] = "systemone"
    DECISIONS_TIMEOUT: int = 120
    EMBEDDING_BASE_URL: str = ""
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_MODEL: str = ""
    EMBEDDING_TIMEOUT: int = 120
    LOOKUP_BASE_URL: str = ""
    LOOKUP_API_KEY: str = ""
    LOOKUP_DEFAULT_LANGUAGE: str = "en"
    LOOKUP_CANDIDATE_LIMIT: int = 5
    NER_LINKING_ENABLED: bool = False
    NER_LINKING_MODE: str = "llm"

    SUMMARY_MAX_INPUT_CHARS: int = 50000
    SUMMARY_MAX_OUTPUT_CHARS: int = 1000
    NER_ENTITY_TYPES: str = "PER,ORG,GPE,PRODUCT,EVENT,GROUP,MALWARE,TOOL,TACTIC,TECHNIQUE,SECTOR,INDICATOR"
    CLUSTER_MAX_CONTENT_CHARS_PER_STORY: int = 800
    CLUSTER_TITLE_CHARS: int = 300
    CLUSTER_LEAD_CHARS: int = 100
    CLUSTER_RECOVER_INVALID_OUTPUT: bool = True

    @property
    def ner_entity_types(self) -> list[str]:
        return [item.strip() for item in self.NER_ENTITY_TYPES.split(",") if item.strip()]


Config = Settings()
