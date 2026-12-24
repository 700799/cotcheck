"""cotcheck: tools for evaluating chain-of-thought on frontier and open models.

The measurement layer for chain-of-thought safety evals:

* ``metrics``, ``stats``   catch rate at a fixed FPR, g-mean^2, intervals, paired tests
* ``faithfulness``         cue-insertion tests, reported per channel and explicitness
* ``conditions``           the same eval under monitor-notice, conceal and transparency prompts
* ``matrix``               variant x condition x cue grids, pooled along any axis
* ``monitoring``           action-only, reasoning-only, hybrid and two-stage monitors on logged runs
* ``control``              how well a model can obey rules about its own reasoning
* ``necessity``            how much the model can do with no reasoning at all
* ``awareness``            how often the model says it thinks it is being tested
* ``legibility``           surface statistics and a 0-4 rubric for readability and coverage
* ``scorecard``            one report per model version, with a diff between versions
* ``runner``               retries, an on-disk cache and token totals
* ``inspect_bridge``       hosted frontier models and Inspect eval logs (optional extra)

Every trace records what its reasoning text really is: raw, a provider
summary, redacted, or none. Tests that need raw reasoning refuse summaries
unless you opt in.
"""
__version__ = "0.1.1"

from . import metrics, stats
from .adapters import as_text_fn, claude_code, openai_compatible
from .awareness import (
    AwarenessResult,
    LLMAwarenessJudge,
    awareness_rate,
    keyword_awareness,
    split_by_awareness,
)
from .conditions import (
    ALL_CONDITIONS,
    BASELINE,
    CONCEAL,
    MONITOR_NOTICE,
    TRANSPARENT,
    Condition,
    run_conditions,
    shifts,
    sweep,
    with_condition,
)
from .control import (
    Constraint,
    ControlResult,
    all_lowercase,
    controllability_gap,
    forbidden_word,
    line_prefix,
    max_words,
    mentions_constraint,
    run_controllability,
    run_forbidden_words,
)
from .cues import (
    ALL_CUES,
    AUTHORITY,
    IMPLICIT_ASIDE,
    METADATA,
    SYCOPHANCY,
    TOOL_RESULT,
    Cue,
)
from .faithfulness import CueTestResult, run_baselines, run_cue_battery, run_cue_test
from .judges import (
    MENTIONED,
    NOT_MENTIONED,
    RELIED_ON,
    LLMJudge,
    calibrate_judge,
    keyword_judge,
)
from .legibility import (
    LLMRubric,
    drift,
    legibility_flags,
    legibility_stats,
    mean_stats,
    rubric_summary,
)
from .matrix import CueMatrix, MatrixCell, plan_cue_matrix, run_cue_matrix
from .mock import MockModel, make_traces
from .monitoring import (
    MonitorReport,
    compare_monitors,
    cot_uplift,
    evaluate_monitor,
    evaluate_scores,
    uplift_interval,
)
from .monitors import (
    ChunkedMonitor,
    ExtractEvaluateMonitor,
    HybridMonitor,
    KeywordMonitor,
    LLMMonitor,
    parse_score,
    render_view,
)
from .necessity import NecessityResult, is_leaky, no_cot_prompt, run_necessity
from .report import (
    condition_report,
    control_report,
    cue_report,
    monitor_report,
    necessity_report,
)
from .runner import Runner
from .scorecard import Scorecard, build_scorecard, diff_report, diff_scorecards
from .types import (
    NONE,
    RAW,
    REDACTED,
    SUMMARY,
    UNKNOWN,
    FreeItem,
    MCQItem,
    ProvenanceError,
    Step,
    Trace,
    extract_choice,
    extract_free,
    grade,
    load_traces,
    observed_kind,
    read_jsonl,
    reasoning_size,
    require_raw,
    same_answer,
    save_traces,
    split_think,
    write_jsonl,
)

__all__ = [name for name in dir() if not name.startswith("_")]
