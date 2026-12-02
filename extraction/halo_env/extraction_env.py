"""DRAFT ExtractionEnvironment for Halo's environment arm (async GRPO).

Status: DRAFT — written against halo-refs/custom-environments.md (2026-12-02).
Cannot be tested until the competition repo exists (Phase 1). Open items are
tracked in docs/project/ARCHITECTURE.md. Migrates to the competition repo.

Contract notes honored here:
- _grade_episode returns EpisodeGrade (never define _compute_reward).
- Build trajectories via self._init_trajectory.
- Declare nudge constants (base raises NotImplementedError otherwise).
- Forward **kwargs to super().__init__.
"""
from __future__ import annotations

# ruff: noqa: F401  (halo imports only resolve inside the Halo image)
try:
    from halo.environments.environment_base import EnvironmentBase
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import StepOutcome
    from halo.environments.registry import register_environment
except ImportError:  # outside the Halo image this module is a design draft only
    EnvironmentBase = object
    EpisodeGrade = None
    StepOutcome = None
    register_environment = None

from extractkit.reward import reward as extraction_reward
from extractkit.schemas import SCHEMAS

SYSTEM_PROMPT = (
    "You are a precise data-extraction engine. Read the page text and extract the "
    "requested fields into ONE JSON object matching the schema exactly. Use null for "
    "fields not stated in the text; never invent values. Output ONLY the JSON object."
)


class ExtractionEnvironment(EnvironmentBase):
    DEFAULT_MAX_TURNS = 1
    requires_answer = False

    LENGTH_CUTOFF_NUDGE = "Your answer was cut off. Output ONLY the complete JSON object."
    LENGTH_CUTOFF_NUDGE_NO_REASONING = "Output ONLY the complete JSON object, no reasoning."
    EMPTY_TURN_NUDGE = "You produced no output. Output ONLY the JSON object for the schema."
    EMPTY_TURN_NUDGE_NO_REASONING = "Output ONLY the JSON object, no reasoning."
    TOOLLESS_LENGTH_CUTOFF_NUDGE = LENGTH_CUTOFF_NUDGE
    TOOLLESS_EMPTY_TURN_NUDGE = EMPTY_TURN_NUDGE

    def _reset_single(self, prompt, context=None):
        ctx = context or {}
        # VERIFY in competition repo: how dataset rows land in context.
        # Expected cells: gold (dict), family (str), source_text (str).
        return self._init_trajectory(
            prompt, context,
            extra_info={
                "gold": ctx.get("gold"),
                "family": ctx.get("family"),
                "source_text": ctx.get("source_text", ""),
            },
        )

    def _step_single(self, trajectory, action, context=None):
        # Single-turn task: the first completion ends the episode.
        trajectory.info["completed"] = True
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _grade_episode(self, trajectory, context=None):
        info = trajectory.info
        gold, family = info.get("gold"), info.get("family")
        if gold is None or family not in SCHEMAS:
            # No signal: mark invalid so the row leaves the group baseline.
            from halo.environments.episodes.episode_scoring import (
                EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY,
            )
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = "missing gold/family in context"
            return EpisodeGrade(0.0)
        completion = trajectory.messages[-1].content if trajectory.messages else ""
        item = {"gold": gold, "family": family, "source_text": info.get("source_text", ""),
                "id": "episode"}
        r = extraction_reward(completion, item)["reward"]
        return EpisodeGrade(r)


if register_environment is not None:
    register_environment("extraction", lambda env_config: ExtractionEnvironment(**env_config))
