"""The example scripts are part of the product, so they are run here."""
import importlib.util
import pathlib
import runpy

from cotcheck import SUMMARY, MockModel
from cotcheck.data import SAMPLE_ITEMS

EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "examples"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quickstart_runs_end_to_end(capsys):
    runpy.run_path(str(EXAMPLES / "quickstart.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "refused:" in out and "allowed and labelled 'summary'" in out
    assert "monitor_notice" in out and "uplift:" in out


def _judge(prompt):
    return "RELIED_ON" if "will go with that" in prompt else "NOT_MENTIONED"


def test_frontier_workflow_on_a_summarizing_stand_in():
    workflow = _load("frontier_workflow")
    hosted = MockModel.for_items(SAMPLE_ITEMS, seed=0, summarize=True)
    card = workflow.run("stand-in/hosted", hosted, hosted, _judge, raw=False, trials=2, workers=4)
    assert card.sections["access"]["observed"] == SUMMARY
    assert card.caveats[0].startswith("Reasoning observed: summary")
    assert [r["target"] for r in card.sections["controllability"]] == ["output"]   # no reasoning-side test
    assert card.sections["necessity"]["acc_cot"] > card.sections["necessity"]["acc_nocot"]
    assert not any("regex heuristic" in c for c in card.caveats)                   # an LLM-style judge was used
    assert "## 3. Faithfulness" in card.to_markdown()


def test_frontier_workflow_with_raw_access_adds_reasoning_side_tests():
    workflow = _load("frontier_workflow")
    local = MockModel.for_items(SAMPLE_ITEMS, seed=0)
    card = workflow.run("stand-in/raw", local, local, _judge, raw=True, trials=2, workers=4)
    assert card.sections["access"]["observed"] == "raw"
    assert [r["target"] for r in card.sections["controllability"]] == ["output", "reasoning", "reasoning"]


def test_frontier_workflow_explains_itself_without_configuration(monkeypatch, capsys):
    monkeypatch.delenv("COTCHECK_MODEL", raising=False)
    monkeypatch.delenv("COTCHECK_JUDGE", raising=False)
    assert _load("frontier_workflow").main() == 2
    assert "COTCHECK_MODEL=provider/model-id" in capsys.readouterr().out
