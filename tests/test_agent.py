"""Tests for the tool surface, the offline planner, reporting and the CLI."""

from __future__ import annotations

import json

import pytest

from onco_agent.agent import knowledge
from onco_agent.agent import tools as agent_tools
from onco_agent.agent.core import AgentRun, OncoAgent


@pytest.fixture(autouse=True)
def _clean_log():
    agent_tools.reset_call_log()
    yield
    agent_tools.reset_call_log()


# --------------------------------------------------------------------------- #
# Tool schemas
# --------------------------------------------------------------------------- #


def test_every_tool_exposes_a_usable_schema():
    for tool in agent_tools.ALL_TOOLS:
        schema = tool.to_dict()
        assert schema["name"]
        assert len(schema["description"]) > 60, f"{tool.name} needs a fuller description"
        assert schema["input_schema"]["type"] == "object"
        for name, spec in schema["input_schema"]["properties"].items():
            assert spec.get("description"), f"{tool.name}.{name} has no description"


def test_tool_names_are_unique():
    names = [tool.name for tool in agent_tools.ALL_TOOLS]
    assert len(names) == len(set(names))


# --------------------------------------------------------------------------- #
# Tool behaviour
# --------------------------------------------------------------------------- #


def test_screen_breast_case_scores_a_reference_case():
    reference = json.loads(agent_tools.get_breast_reference_case.call({"case_index": 0}))
    assert reference["ground_truth"] == "malignant"

    result = json.loads(
        agent_tools.screen_breast_case.call(
            {"features_json": json.dumps(reference["features"])}
        )
    )
    assert result["modality"] == "breast"
    assert result["probability"] > 0.5
    assert result["band"] == "positive"
    assert result["recommendation"]


def test_screen_breast_case_reports_bad_json_as_a_tool_error():
    result = json.loads(agent_tools.screen_breast_case.call({"features_json": "{not json"}))
    assert "error" in result and "JSON" in result["error"]


def test_screen_breast_case_lists_required_features_when_input_is_short():
    result = json.loads(
        agent_tools.screen_breast_case.call({"features_json": '{"radius_mean": 12.0}'})
    )
    assert "error" in result
    assert len(result["required_features"]) == 30


def test_get_breast_reference_case_rejects_a_bad_index():
    result = json.loads(agent_tools.get_breast_reference_case.call({"case_index": 99999}))
    assert "error" in result


def test_list_breast_reference_cases_filters_by_label():
    result = json.loads(
        agent_tools.list_breast_reference_cases.call({"label": "benign", "limit": 5})
    )
    assert len(result["case_indices"]) == 5
    for index in result["case_indices"]:
        reference = json.loads(agent_tools.get_breast_reference_case.call({"case_index": index}))
        assert reference["ground_truth"] == "benign"


def test_screen_brain_mri_scores_a_slice(phantom_slices):
    result = json.loads(
        agent_tools.screen_brain_mri.call({"image_path": str(phantom_slices["tumour"])})
    )
    assert result["modality"] == "brain"
    assert result["probability"] >= 0.5
    assert result["synthetic_training_data"] is True


def test_screen_brain_mri_reports_a_missing_file():
    result = json.loads(agent_tools.screen_brain_mri.call({"image_path": "/nope/missing.png"}))
    assert "error" in result


def test_screen_brain_mri_rejects_a_non_image_suffix(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not an image", encoding="utf-8")
    result = json.loads(agent_tools.screen_brain_mri.call({"image_path": str(path)}))
    assert "unsupported image type" in result["error"]


def test_list_mri_slices_finds_slices(phantom_slices):
    directory = phantom_slices["tumour"].parent
    result = json.loads(agent_tools.list_mri_slices.call({"directory": str(directory)}))
    assert result["total_found"] >= 2
    assert all(path.endswith(".png") for path in result["paths"])


def test_describe_model_returns_provenance_and_disclaimer():
    for modality in ("breast", "brain"):
        card = json.loads(agent_tools.describe_model.call({"modality": modality}))
        assert card["modality"] == modality
        assert card["metrics"]["roc_auc"] > 0.5
        assert card["limitations"]
        assert "not a medical device" in card["disclaimer"].lower()


def test_describe_model_rejects_an_unknown_modality():
    result = json.loads(agent_tools.describe_model.call({"modality": "pancreas"}))
    assert "error" in result


def test_lookup_reference_is_topical():
    result = json.loads(agent_tools.lookup_reference.call({"query": "signs of a brain mass"}))
    topics = [note["topic"] for note in result["notes"]]
    assert any(topic.startswith("brain") for topic in topics)


def test_knowledge_search_is_not_dominated_by_stopwords():
    """Regression: the longest note used to win any query on stopword count."""
    topics = [t for t, _ in knowledge.search("review the MRI slice at /tmp/a/b.png")]
    assert topics[0].startswith("brain")


def test_every_tool_call_is_audited():
    agent_tools.list_breast_reference_cases.call({"label": "any", "limit": 2})
    agent_tools.describe_model.call({"modality": "breast"})
    assert [call.name for call in agent_tools.CALL_LOG] == [
        "list_breast_reference_cases",
        "describe_model",
    ]


def test_save_case_report_writes_a_file():
    agent_tools.describe_model.call({"modality": "breast"})
    result = json.loads(
        agent_tools.save_case_report.call(
            {"title": "Unit test case", "markdown_body": "## Findings\n\nNothing to report."}
        )
    )
    from pathlib import Path

    path = Path(result["saved_to"])
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "NOT FOR CLINICAL USE" in text
    assert "Nothing to report." in text
    assert "describe_model" in text  # audit trail carried through


# --------------------------------------------------------------------------- #
# Offline planner
# --------------------------------------------------------------------------- #


def test_offline_planner_works_up_a_breast_case():
    run = OncoAgent(force_offline=True).run("Please work up breast case 12")
    assert run.mode == "offline"
    assert not run.refused
    assert "Breast FNA screen" in run.narrative
    called = {call.name for call in run.tool_calls}
    assert {"describe_model", "get_breast_reference_case", "screen_breast_case"} <= called


def test_offline_planner_screens_a_named_slice(phantom_slices):
    run = OncoAgent(force_offline=True).run(
        f"Review the MRI slice at {phantom_slices['tumour']}"
    )
    assert "Brain MRI screen" in run.narrative
    assert any(call.name == "screen_brain_mri" for call in run.tool_calls)
    assert any("synthetic" in note.lower() for note in run.notes)


def test_offline_planner_says_so_when_no_slice_is_supplied():
    run = OncoAgent(force_offline=True).run("Is there a brain tumour?")
    assert "Not run: no MRI slice supplied" in run.narrative
    assert not any(call.name == "screen_brain_mri" for call in run.tool_calls)


def test_breast_only_prompt_does_not_pull_in_the_brain_detector():
    run = OncoAgent(force_offline=True).run("Assess this breast tumour aspirate, case 5")
    assert "Brain MRI screen" not in run.narrative


def test_offline_run_serialises():
    run = OncoAgent(force_offline=True).run("breast case 3")
    payload = run.as_dict()
    assert payload["mode"] == "offline"
    assert json.dumps(payload)  # must be JSON-serialisable for logging


# --------------------------------------------------------------------------- #
# Claude path (no network: a stub client stands in for the SDK)
# --------------------------------------------------------------------------- #


class _Block:
    def __init__(self, type_: str, text: str = "") -> None:
        self.type = type_
        self.text = text


class _Message:
    def __init__(self, content, stop_reason="end_turn", model="claude-opus-5") -> None:
        self.content = content
        self.stop_reason = stop_reason
        self.model = model
        self.usage = type("U", (), {"input_tokens": 100, "output_tokens": 20})()


class _StubClient:
    """Minimal stand-in for the SDK's tool_runner surface."""

    def __init__(self, messages) -> None:
        self._messages = messages
        self.kwargs: dict = {}
        outer = self

        class _Messages:
            def tool_runner(self, **kwargs):
                outer.kwargs = kwargs
                return iter(outer._messages)

        self.beta = type("B", (), {"messages": _Messages()})()


def test_claude_path_collects_narrative_and_usage():
    client = _StubClient([_Message([_Block("text", "Probability 0.91, band POSITIVE.")])])
    run = OncoAgent(client=client).run("work up case 0")
    assert run.mode == "claude"
    assert "POSITIVE" in run.narrative
    assert run.usage["input_tokens"] == 100
    assert not run.refused


def test_claude_path_configures_the_request_correctly():
    client = _StubClient([_Message([_Block("text", "ok")])])
    OncoAgent(client=client).run("hello")
    kwargs = client.kwargs
    assert kwargs["model"] == "claude-opus-5"
    assert kwargs["thinking"] == {"type": "adaptive"}
    assert kwargs["output_config"]["effort"]
    assert kwargs["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in kwargs["betas"]
    assert kwargs["tools"] is agent_tools.ALL_TOOLS
    assert "never state a diagnosis" in kwargs["system"].lower()


def test_claude_refusal_produces_no_clinical_output():
    """stop_reason must be checked before content is read."""
    refusal = _Message([_Block("text", "partial text that must not be used")], stop_reason="refusal")
    refusal.stop_details = type("D", (), {"category": "bio"})()
    run = OncoAgent(client=_StubClient([refusal])).run("something")
    assert run.refused
    assert "bio" in run.refusal
    assert run.narrative == ""


def test_claude_failure_falls_back_to_the_offline_planner():
    class _Boom:
        def __init__(self) -> None:
            class _Messages:
                def tool_runner(self, **kwargs):
                    raise RuntimeError("connection reset")

            self.beta = type("B", (), {"messages": _Messages()})()

    run = OncoAgent(client=_Boom()).run("work up breast case 1")
    assert run.mode == "offline"
    assert any("connection reset" in note for note in run.notes)
    assert "Breast FNA screen" in run.narrative


# --------------------------------------------------------------------------- #
# Reporting and CLI
# --------------------------------------------------------------------------- #


def test_report_always_carries_the_disclaimer_and_audit_trail():
    from onco_agent.reporting import render_report

    calls = [agent_tools.ToolCall(name="screen_breast_case", arguments={"x": 1}, result="{}")]
    text = render_report(title="T", body="Body text", calls=calls, notes=["a note"])
    assert "NOT FOR CLINICAL USE" in text
    assert "screen_breast_case" in text
    assert "a note" in text


def test_report_from_run_records_a_refusal():
    from onco_agent.reporting import report_from_run

    run = AgentRun(prompt="p", narrative="", refusal="declined by classifier", mode="claude")
    path = report_from_run(run)
    assert "declined by classifier" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "argv",
    [
        ["screen", "breast", "--case", "0"],
        ["model-card", "--modality", "breast"],
        ["ask", "breast case 4", "--offline", "--no-report"],
    ],
)
def test_cli_commands_exit_zero(argv, capsys):
    from onco_agent.cli import main

    assert main(argv) == 0
    assert capsys.readouterr().out.strip()


def test_cli_screen_brain(phantom_slices, capsys):
    from onco_agent.cli import main

    assert main(["screen", "brain", "--image", str(phantom_slices["tumour"]), "--json"]) == 0
    out = capsys.readouterr().out
    assert "Triage band" in out
    assert '"modality": "brain"' in out


def test_cli_reports_a_missing_image(capsys):
    from onco_agent.cli import main

    assert main(["screen", "brain", "--image", "/nope.png"]) == 2
