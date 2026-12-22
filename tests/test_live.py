"""One small run against a real model. Off unless you ask for it.

    COTCHECK_LIVE_MODEL=groq/openai/gpt-oss-120b COTCHECK_LIVE_KIND=raw pytest -m live -s

It makes at most 60 calls. The key is read from the environment by Inspect.
"""
import os
from dataclasses import replace

import pytest

from cotcheck import PRESETS, Budget, ModelSet, RateLimiter, Runner, run_suite

NAME = os.environ.get("COTCHECK_LIVE_MODEL")


@pytest.mark.live
@pytest.mark.skipif(not NAME, reason="set COTCHECK_LIVE_MODEL to run against a real model")
def test_a_real_model_answers_readably(tmp_path):
    from cotcheck.inspect_bridge import inspect_model

    call = inspect_model(NAME, reasoning_kind=os.environ.get("COTCHECK_LIVE_KIND"), max_retries=5, timeout=300)
    model = Runner(call, name=NAME, cache_path=str(tmp_path / "live.jsonl"), budget=Budget(60),
                   limiter=RateLimiter(rpm=int(os.environ.get("COTCHECK_LIVE_RPM", "20"))))
    config = replace(PRESETS["smoke"], workers=1, only=("cues", "pairs"))
    result = run_suite(ModelSet(NAME, model), config, progress=print)
    print(result.card.to_markdown())
    assert result.ok, result.statuses
    assert result.results["pairs"].scored >= 5          # answers could be read
    assert result.results["cues"][0].n_pairs >= 6
