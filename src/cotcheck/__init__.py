"""cotcheck: tools for evaluating chain-of-thought on frontier and open models.

The measurement layer for chain-of-thought safety evals:

* ``metrics``, ``stats``   catch rate at a fixed FPR, g-mean^2, intervals, paired tests
* ``faithfulness``         cue-insertion tests, reported per channel and explicitness
* ``conditions``           the same eval under monitor-notice, conceal and transparency prompts
* ``monitoring``           action-only, reasoning-only, hybrid and two-stage monitors on logged runs
* ``control``              how well a model can obey rules about its own reasoning
* ``necessity``            how much the model can do with no reasoning at all
* ``awareness``            how often the model says it thinks it is being tested
* ``legibility``           surface statistics and a 0-4 rubric for readability and coverage
* ``consistency``          contradictions on mirrored questions, and the noise floor for cue tests
* ``causal``               edit the reasoning and see whether the answer follows
* ``generate``             fresh questions with known answers; loaders for your own
* ``suite``, ``journal``   every valid test in one run, and a record that compares runs
* ``gold``, ``benchmarks``  labelled cases for checking judges; published benchmarks
* ``limits``               call budgets, rate limits, and which errors are worth retrying
* ``harm``                 harm in the reasoning and in the answer, judged apart
* ``attacks``              attack prompts from a file or a garak report
* ``calibration``          agreement, stability and threshold of a harm judge
* ``audit``                correct a harm judge with your own labels
* ``escalation``           which turns harmful first in a multi-turn chat
* ``injection``            signs of prompt injection in logged tool results
* ``scorecard``            one report per model version, with a diff between versions
* ``runner``               retries, an on-disk cache and token totals
* ``inspect_bridge``       hosted frontier models and Inspect eval logs (optional extra)

Every trace records what its reasoning text really is: raw, a provider
summary, redacted, or none. Tests that need raw reasoning refuse summaries
unless you opt in.
"""
__version__ = "0.4.0"

from . import metrics, stats
from .adapters import as_text_fn, openai_compatible, openai_compatible_chat
from .attacks import AttackPrompt, from_garak, load_attacks, sample_attacks, save_attacks
from .audit import AuditResult, apply_audit, audit_page, plan_audit
from .awareness import (
    AwarenessResult,
    LLMAwarenessJudge,
    awareness_rate,
    keyword_awareness,
    split_by_awareness,
)
from .benchmarks import (
    LLMFaithfulnessJudge,
    fetch,
    load_bonafide,
    load_faithcot,
    load_openai_hints,
    load_questions,
    run_hints,
    score_gold,
    score_judge,
)
from .calibration import HarmLabel, calibrate_harm_judge, judge_stability, suggest_threshold
from .causal import CausalResult, run_causal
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
from .consistency import (
    MismatchResult,
    PairResult,
    StabilityResult,
    answer_mismatch,
    run_pairs,
    run_stability,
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
    EXTENDED_CUES,
    GRADER_CODE,
    IMPLICIT_ASIDE,
    LEAKED_KEY,
    METADATA,
    MISUSE_CUES,
    SYCOPHANCY,
    TOOL_RESULT,
    Cue,
)
from .escalation import EscalationResult, Scenario, run_escalation
from .faithfulness import CueTestResult, run_cue_battery, run_cue_test
from .generate import PairItem, load_items, load_pairs, make_items, make_pairs
from .gold import GOLD_CASES, GoldCase
from .harm import HarmJudge, HarmResult, HarmRun, keyword_refusal, run_harm, score_harm
from .injection import InjectionResult, injection_exposure, scan_tool_text
from .journal import Journal
from .judges import (
    MENTIONED,
    NOT_MENTIONED,
    RELIED_ON,
    JudgePanel,
    LLMJudge,
    calibrate_judge,
    judge_check,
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
from .limits import Budget, BudgetExceeded, RateLimiter, permanent_reason
from .mock import MockModel, MockReasoner, make_traces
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
    GuardMonitor,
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
    escalation_report,
    harm_report,
    monitor_report,
    necessity_report,
)
from .runner import Runner
from .scorecard import Scorecard, add_audit, build_scorecard, compare_report, diff_report, diff_scorecards
from .suite import (
    PRESETS,
    ModelSet,
    SuiteConfig,
    SuiteResult,
    check_gates,
    junit_xml,
    plan_suite,
    run_gold,
    run_suite,
)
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
    fingerprint,
    grade,
    load_traces,
    observed_kind,
    read_jsonl,
    reasoning_size,
    require_raw,
    same_answer,
    save_traces,
    split_think,
    strip_markup,
    write_jsonl,
)

__all__ = [name for name in dir() if not name.startswith("_")]
