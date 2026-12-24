"""The example scripts are part of the product, so they are run here."""
import importlib.util
import json
import pathlib
import runpy
import subprocess
import sys
import types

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


def _run_first_run_notebook(monkeypatch, tmp_path, model_name, stand_in):
    """Run the Colab notebook with Colab, pip and the provider replaced by stand-ins."""
    import cotcheck.inspect_bridge as bridge

    notebook = json.loads((EXAMPLES / "first_real_run.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    source = "\n\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    assert "userdata.get(key_name)" in source          # the key comes from Colab Secrets,
    assert "API_KEY\"] = \"" not in source              # and is never written into a cell
    default = 'MODEL = "google/gemini-4-hydrogen"'
    assert source.count(default) == 1
    source = source.replace(default, f'MODEL = "{model_name}"')

    seen = {"installs": [], "shown": [], "secrets": [], "connects": []}
    monkeypatch.setattr(subprocess, "check_call", lambda command, **kwargs: seen["installs"].append(command) or 0)
    colab = types.ModuleType("google.colab")
    colab.userdata = types.SimpleNamespace(get=lambda name: seen["secrets"].append(name) or "not-a-real-key")
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    display = types.ModuleType("IPython.display")
    display.Markdown, display.display = str, seen["shown"].append
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", display)

    def fake_inspect_model(name, **config):
        seen["connects"].append((name, config))
        return stand_in

    monkeypatch.setattr(bridge, "inspect_model", fake_inspect_model)
    for key in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(key, "")                      # restored after the test
    monkeypatch.chdir(tmp_path)
    exec(compile(source, "first_real_run.ipynb", "exec"), {"__name__": "__main__"})
    return seen


def test_first_real_run_notebook_on_the_default_free_model(monkeypatch, tmp_path, capsys):
    hosted = MockModel.for_items(SAMPLE_ITEMS, seed=0, summarize=True)
    seen = _run_first_run_notebook(monkeypatch, tmp_path, "google/gemini-4-hydrogen", hosted)
    assert seen["installs"][0][-2:] == ["cotcheck[inspect]", "google-genai"]
    assert seen["secrets"] == ["GOOGLE_API_KEY"]
    assert all(config["reasoning_kind"] is None for _, config in seen["connects"])   # the bridge decides
    assert [config["reasoning_effort"] for _, config in seen["connects"]] == ["medium", "none", "none"]
    assert "Reasoning observed: **summary**" in seen["shown"][0] and "## 3. Faithfulness" in seen["shown"][0]
    saved = sorted(p.name for p in tmp_path.glob("google_*"))
    assert saved == ["google_gemini-4-hydrogen.json", "google_gemini-4-hydrogen.md"]
    assert (tmp_path / "runs" / "model.jsonl").exists()
    assert "10 calls finished" in capsys.readouterr().out


def test_first_real_run_notebook_on_groq_labels_reasoning_raw(monkeypatch, tmp_path):
    local = MockModel.for_items(SAMPLE_ITEMS, seed=0)
    seen = _run_first_run_notebook(monkeypatch, tmp_path, "groq/openai/gpt-oss-120b", local)
    assert seen["installs"][0][-3:] == ["cotcheck[inspect]", "groq", "openai"]
    assert seen["secrets"] == ["GROQ_API_KEY"]
    assert all(name == "groq/openai/gpt-oss-120b" and config["reasoning_kind"] == "raw"
               for name, config in seen["connects"])
    assert "Reasoning observed: **raw**" in seen["shown"][0]
    assert (tmp_path / "groq_openai_gpt-oss-120b.md").exists()


def test_cue_matrix_example_runs_offline(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _load("cue_matrix").main([]) == 0
    out = capsys.readouterr().out
    assert "40 cells, 1728 model calls" in out and "## By condition" in out
    assert len(json.loads((tmp_path / "cue_matrix.json").read_text())["cells"]) == 40
