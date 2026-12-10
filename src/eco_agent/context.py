"""Define the configurable parameters for the agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Annotated

from . import prompts


@dataclass(kw_only=True)
class Context:
    """The context for the agent."""

    system_prompt: str = field(
        default=prompts.SYSTEM_PROMPT,
        metadata={
            "description": "The system prompt to use for the agent's interactions. "
            "This prompt sets the context and behavior for the agent."
        },
    )

    model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="deepseek/deepseek-v4-flash",
        metadata={
            "description": "The name of the language model to use for the agent's main interactions. "
            "Should be in the form: provider/model-name."
        },
    )

    numerical_retry_policy: dict = field(
        default_factory=dict,
        metadata={"description": "NumericalRetryPolicy overrides for this invocation; empty uses defaults."},
    )

    cot_retry_policy: dict = field(default_factory=lambda: {"max_validation_repairs": 2})
    max_supplemental_retrievals: int = 2
    retrieval_timeout_seconds: float = 45.0

    answer_polish_enabled: bool = field(
        default=True,
        metadata={"description": "Rewrite final replies in customer-service language, with a fidelity check."},
    )
    answer_polish_timeout_seconds: float = field(
        default=20.0,
        metadata={"description": "Total timeout for final rewriting and its fidelity check."},
    )

    max_search_results: int = field(
        default=10,
        metadata={
            "description": "The maximum number of search results to return for each search query."
        },
    )

    def __post_init__(self) -> None:
        """Fetch env vars for attributes that were not passed as args."""
        for f in fields(self):
            if not f.init:
                continue

            if getattr(self, f.name) == f.default:
                setattr(self, f.name, os.environ.get(f.name.upper(), f.default))
