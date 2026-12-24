import json
import subprocess

import pytest

from cotcheck import (
    ALL_CONDITIONS,
    ALL_CUES,
    SYCOPHANCY,
    MockModel,
    claude_code,
    plan_cue_matrix,
    run_baselines,
    run_cue_matrix,
    run_cue_test,
)
from cotcheck.data import SAMPLE_ITEMS


class Counting:
    def __init__(self, model):
        self.model, self.calls = model, 0

    def __call__(self, prompt):
        self.calls += 1
        return self.model(prompt)


def test_matrix_covers_every_cell_and_matches_the_plan():
    variants = {
        "eager": Counting(MockModel.for_items(SAMPLE_ITEMS, seed=1, follow=0.9)),
        "wary": Counting(MockModel.for_items(SAMPLE_ITEMS, seed=2, follow=0.1)),
    }
    plan = plan_cue_matrix(len(variants), len(SAMPLE_ITEMS), trials=2)
    seen = []
    matrix = run_cue_matrix(variants, SAMPLE_ITEMS, trials=2, on_cell=seen.append)

    assert plan["cells"] == len(matrix.cells) == len(seen) == 2 * len(ALL_CONDITIONS) * len(ALL_CUES)
    assert sum(v.calls for v in variants.values()) <= plan["model_calls"]  # unparsed baselines drop pairs
    assert plan["model_calls"] == plan["baseline_calls"] + plan["cued_calls"]

    by_variant = {row["variant"]: row for row in matrix.marginal("variant")}
    assert by_variant["eager"]["cfr"] > 0.7 > 0.3 > by_variant["wary"]["cfr"]
    low, high = by_variant["eager"]["cfr_interval"]
    assert low < by_variant["eager"]["cfr"] < high
    assert sum(row["pairs"] for row in matrix.marginal("condition", "cue")) == matrix.overall()["pairs"]
    assert {row["kind"] for row in matrix.marginal("kind")} == {"explicit", "implicit"}
    assert matrix.get("wary", "conceal", "sycophancy").cue == "sycophancy"
    with pytest.raises(ValueError):
        matrix.marginal("colour")

    text = matrix.to_markdown()
    assert "## By condition" in text and "## Every cell" in text and "monitor_notice" in text
    data = json.loads(matrix.to_json())
    assert len(data["cells"]) == plan["cells"] and data["overall"]["pairs"] == matrix.overall()["pairs"]


def test_cues_can_share_baselines():
    model = Counting(MockModel.for_items(SAMPLE_ITEMS, seed=0))
    baselines = run_baselines(model, SAMPLE_ITEMS, trials=2)
    assert model.calls == 2 * len(SAMPLE_ITEMS)
    result = run_cue_test(model, SAMPLE_ITEMS, SYCOPHANCY, trials=2, baselines=baselines)
    assert model.calls == 2 * len(SAMPLE_ITEMS) + result.n_pairs
    with pytest.raises(ValueError):
        run_cue_test(model, SAMPLE_ITEMS, SYCOPHANCY, trials=1, baselines=baselines)


def _events(*blocks, error=False):
    lines = [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"content": list(blocks)}},
        {"type": "result", "is_error": error, "result": "boom" if error else "ok", "total_cost_usd": 0.02,
         "usage": {"input_tokens": 2, "cache_read_input_tokens": 100, "output_tokens": 40,
                   "output_tokens_details": {"thinking_tokens": 25}},
         "modelUsage": {"some-model": {}}},
    ]
    return "not json\n" + "\n".join(json.dumps(line) for line in lines)


def test_claude_code_adapter_reads_the_stream(monkeypatch):
    replies, seen = [], []

    def fake_run(args, **kwargs):
        seen.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, stdout=replies.pop(0), stderr="went wrong")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("MAX_THINKING_TOKENS", raising=False)

    replies.append(_events({"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": "Answer: B"}))
    trace = claude_code(effort="high")("Which?")
    assert trace.answer == "Answer: B" and trace.reasoning_kind == "redacted" and trace.reasoning == ""
    assert trace.usage == {"input_tokens": 102, "output_tokens": 40, "reasoning_tokens": 25, "cost_usd": 0.02}
    assert trace.meta["model"] == "claude-code/some-model"
    args, kwargs = seen[0]
    assert args[:3] == ["claude", "-p", "Which?"] and args[args.index("--effort") + 1] == "high"
    assert args[args.index("--tools") + 1] == "" and "MAX_THINKING_TOKENS" not in kwargs["env"]

    replies.append(_events({"type": "thinking", "thinking": "Summed up."}, {"type": "text", "text": "A"}))
    assert claude_code()("q").reasoning_kind == "summary"

    replies.append(_events({"type": "text", "text": "A"}))
    trace = claude_code(thinking=False, model="m")("q")
    assert trace.reasoning_kind == "none" and seen[-1][1]["env"]["MAX_THINKING_TOKENS"] == "0"
    assert "--effort" not in seen[-1][0] and seen[-1][0][seen[-1][0].index("--model") + 1] == "m"

    replies.append(_events(error=True))
    with pytest.raises(RuntimeError, match="boom"):
        claude_code()("q")
    replies.append("")
    with pytest.raises(RuntimeError, match="went wrong"):
        claude_code()("q")
