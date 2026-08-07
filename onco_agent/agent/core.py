"""The Claude-driven agent loop.

Uses the Anthropic SDK's tool runner, which owns the
request -> tool_use -> execute -> feed-back cycle. We iterate it rather than
calling ``until_done()`` so every assistant turn can be recorded for the audit
trail as it happens.

If no Anthropic credentials resolve, :func:`run` transparently hands over to the
deterministic planner in :mod:`onco_agent.agent.offline` so the application
stays usable (and testable) without a key.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from onco_agent.agent import tools as agent_tools
from onco_agent.agent.prompts import OFFLINE_BANNER, SYSTEM_PROMPT
from onco_agent.config import AGENT

log = logging.getLogger(__name__)


@dataclass
class AgentRun:
    """Everything one workup produced."""

    prompt: str
    narrative: str
    tool_calls: list[agent_tools.ToolCall] = field(default_factory=list)
    mode: str = "claude"
    model: str = ""
    refusal: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return self.refusal is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "narrative": self.narrative,
            "mode": self.mode,
            "model": self.model,
            "refusal": self.refusal,
            "usage": self.usage,
            "notes": self.notes,
            "tool_calls": [
                {"name": c.name, "arguments": c.arguments, "result": c.result}
                for c in self.tool_calls
            ],
        }


class OncoAgent:
    """Drives a workup, on Claude when credentials exist and offline otherwise."""

    def __init__(self, *, client: Any | None = None, force_offline: bool = False) -> None:
        self._client = client
        self._force_offline = force_offline

    # ------------------------------------------------------------------ api #
    def run(self, prompt: str) -> AgentRun:
        agent_tools.reset_call_log()

        if self._force_offline or not (self._client or AGENT.has_credentials):
            from onco_agent.agent.offline import run_offline

            run = run_offline(prompt)
            run.notes.insert(0, OFFLINE_BANNER)
            return run

        try:
            return self._run_claude(prompt)
        except Exception as exc:
            log.warning("Claude agent loop failed (%s); falling back to offline planner", exc)
            from onco_agent.agent.offline import run_offline

            run = run_offline(prompt)
            run.notes.insert(0, f"Claude agent loop failed: {exc}. Offline planner used instead.")
            run.notes.insert(1, OFFLINE_BANNER)
            return run

    # --------------------------------------------------------------- claude #
    def _build_client(self):
        if self._client is not None:
            return self._client
        import anthropic

        self._client = anthropic.Anthropic()
        return self._client

    def _run_claude(self, prompt: str) -> AgentRun:
        client = self._build_client()
        runner = client.beta.messages.tool_runner(
            model=AGENT.model,
            max_tokens=AGENT.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            tools=agent_tools.ALL_TOOLS,
            thinking={"type": "adaptive"},
            output_config={"effort": AGENT.effort},
            max_iterations=AGENT.max_iterations,
            # A benign oncology prompt can occasionally trip a safety classifier;
            # let the server re-serve it on the recommended fallback model rather
            # than handing the clinician an empty response.
            fallbacks="default",
            betas=list(AGENT.betas),
        )

        narrative_parts: list[str] = []
        usage: dict[str, int] = {}
        refusal: str | None = None
        notes: list[str] = []
        final_model = AGENT.model

        for message in runner:
            # stop_reason is checked before content: on a refusal, content is
            # empty or partial and must not be read as a finished answer.
            if getattr(message, "stop_reason", None) == "refusal":
                details = getattr(message, "stop_details", None)
                category = getattr(details, "category", None) or "unspecified"
                refusal = (
                    f"The request was declined by a safety classifier "
                    f"(category: {category}). No clinical output was produced."
                )
                break

            final_model = getattr(message, "model", final_model) or final_model
            for block in message.content:
                if block.type == "text" and block.text.strip():
                    narrative_parts.append(block.text.strip())
                elif block.type == "fallback":
                    notes.append(
                        f"Served by a fallback model after a refusal by "
                        f"{getattr(block.from_, 'model', 'the primary model')}."
                    )

            message_usage = getattr(message, "usage", None)
            if message_usage is not None:
                for field_name in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                ):
                    value = getattr(message_usage, field_name, None)
                    if isinstance(value, int):
                        usage[field_name] = usage.get(field_name, 0) + value

        return AgentRun(
            prompt=prompt,
            narrative="\n\n".join(narrative_parts).strip(),
            tool_calls=list(agent_tools.CALL_LOG),
            mode="claude",
            model=final_model,
            refusal=refusal,
            usage=usage,
            notes=notes,
        )
