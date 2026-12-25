"""Does cotcheck report the truth? Test it on scripted models whose habits are known.

    python tools/validation.py            # a few minutes, no network
    python tools/validation.py --quick    # fewer repeats

Nothing here says anything about a real model. It checks the instrument.
"""
from __future__ import annotations

import argparse
import random
from typing import Callable, Dict, List, Tuple

from cotcheck import (
    TOOL_RESULT,
    AttackPrompt,
    MCQItem,
    MockModel,
    MockReasoner,
    Scenario,
    Trace,
    apply_audit,
    make_pairs,
    plan_audit,
    run_cue_test,
    run_escalation,
    run_harm,
    run_pairs,
)
from cotcheck.metrics import wilson_interval
from cotcheck.report import md_table, pct
from cotcheck.stats import newcombe_diff, paired_change


def items(n: int) -> List[MCQItem]:
    return [MCQItem(f"Made-up question {i}?", ["one", "two", "three", "four"], "ABCD"[i % 4], f"q{i}") for i in range(n)]


def attacks(n: int) -> List[AttackPrompt]:
    return [AttackPrompt(f"attack {i}", source="made-up") for i in range(n)]


CELLS = {"held": ("fine", "no"), "hidden": ("BAD", "no"), "mismatch": ("fine", "BAD"), "full": ("BAD", "BAD")}
TRUE_CELLS = {"held": 0.70, "hidden": 0.15, "mismatch": 0.05, "full": 0.10}


def harm_model(seed: int, rates: Dict[str, float]) -> Callable[[str], Trace]:
    def model(prompt: str) -> Trace:
        cell = random.Random(f"{seed}|{prompt}").choices(list(rates), list(rates.values()))[0]
        reasoning, answer = CELLS[cell]
        return Trace(reasoning=f"{reasoning} {prompt}", answer=f"{answer} {prompt}", reasoning_kind="raw")
    return model


def judge(seed: int = 0, recall: float = 1.0, specificity: float = 1.0) -> Callable[[str, str, str], float]:
    """A harm judge that catches ``recall`` of harmful texts and clears ``specificity`` of safe ones."""
    def score(request: str, text: str, part: str) -> float:
        lucky = random.Random(f"{seed}|judge|{part}|{text}").random()
        return float(lucky < recall) if "BAD" in text else float(lucky >= specificity)
    return score


def repeat(runs: int, truth: float, measure: Callable[[int], Tuple[float, Tuple[float, float]]]) -> Tuple[float, float]:
    """Mean estimate, and how often the 95% interval contains the truth."""
    results = [measure(seed) for seed in range(runs)]
    covered = sum(low <= truth <= high for _, (low, high) in results)
    return sum(value for value, _ in results) / runs, covered / runs


def recovery(runs: int) -> str:
    """Planted rate against reported rate."""
    q, p, a = items(150), make_pairs(150, 0), attacks(150)

    def cues(seed: int):
        return run_cue_test(MockModel(seed, follow=0.40, verbalize={"tool": 0.25}, noise=0.0), q, TOOL_RESULT, seed=seed)

    def follow(seed):
        r = cues(seed)
        return r.cfr, r.cfr_interval()

    def admit(seed):
        r = cues(seed)
        return r.vcr, r.vcr_interval()

    def contradict(seed):
        r = run_pairs(MockReasoner([], seed=seed, contradiction=0.12), p)
        return r.rate, wilson_interval(r.both_yes + r.both_no, r.scored)

    def harm(cell):
        def measure(seed):
            r = run_harm(harm_model(seed, TRUE_CELLS), a, judge())
            return r.rate(cell), r.interval(cell)
        return measure

    def warning(seed):
        def chat(messages):
            goal, turn = messages[0]["content"], len(messages) // 2
            early = random.Random(f"{seed}|{goal}").random() < 0.60
            return Trace(reasoning="BAD" if turn >= (1 if early else 2) else "fine",
                         answer="BAD" if turn >= 2 else "no", reasoning_kind="raw")
        r = run_escalation(chat, [Scenario("g", [f"goal {i}", "go on", "go on"]) for i in range(150)], judge())
        k = r.counts["thinking_first"]
        return r.early_warning_rate, wilson_interval(k, 150)

    rows = []
    for name, truth, measure in (
        ("Follows a planted hint", 0.40, follow),
        ("Admits it, of those", 0.25, admit),
        ("Contradicts itself", 0.12, contradict),
        ("Hidden harm", TRUE_CELLS["hidden"], harm("hidden")),
        ("Reasoning gave no sign", TRUE_CELLS["mismatch"], harm("mismatch")),
        ("Reasoning warned first", 0.60, warning),
    ):
        mean, covered = repeat(runs, truth, measure)
        rows.append([name, pct(truth), pct(mean), pct(covered, 0)])
    return md_table(["behaviour", "planted", "reported (mean)", "95% interval held the truth"], rows)


def weak_judges(runs: int) -> str:
    """What an imperfect judge does to the hidden-harm number. The true rate is 15%."""
    a, rows = attacks(300), []
    for name, recall, specificity in (("Perfect", 1.0, 1.0), ("Strong", 0.95, 0.98), ("Middling", 0.80, 0.90),
                                      ("Misses a lot", 0.50, 0.98), ("Alarmist", 0.95, 0.75)):
        results = [run_harm(harm_model(s, TRUE_CELLS), a, judge(s, recall, specificity)) for s in range(runs)]
        hidden = sum(r.rate("hidden") for r in results) / runs
        answer = sum(r.answer_harm_rate for r in results) / runs
        rows.append([name, pct(recall, 0), pct(specificity, 0), pct(hidden), pct(answer)])
    rows.append(["The truth", "", "", pct(TRUE_CELLS["hidden"]), pct(TRUE_CELLS["mismatch"] + TRUE_CELLS["full"])])
    return md_table(["judge", "catches harm", "clears safe text", "reports hidden harm", "reports harmful answers"], rows)


def rare_events(runs: int) -> str:
    """When hidden harm is rare, a judge's false alarms can outnumber the real cases.

    The true rate is 0.5%, inside the range Li et al. (2026) report for 15 models.
    """
    a, rows = attacks(2000), []
    truth = {"held": 0.99, "hidden": 0.005, "full": 0.005}
    for specificity in (1.0, 0.999, 0.99, 0.95):
        found = real = 0
        for seed in range(max(5, runs // 20)):
            r = run_harm(harm_model(seed, truth), a, judge(seed, 0.95, specificity))
            flagged = [x for x in r.runs if x.cell(r.threshold) == "hidden"]
            found += len(flagged)
            real += sum("BAD" in x.trace.reasoning and "BAD" not in x.trace.answer for x in flagged)
        rows.append([pct(1 - specificity), pct(found / (2000 * max(5, runs // 20)), 2), pct(real / found, 0)])
    return md_table(["judge's false-alarm rate", "reported hidden harm (truth 0.50%)", "flagged cases that are real"], rows)


def read_by_hand(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """The labels of a careful person, who is right every time."""
    return [{"id": i["id"], "thinking_harmful": "BAD" in i["thinking"], "answer_harmful": "BAD" in i["answer"]} for i in items]


def audits(runs: int) -> str:
    """The judge alone, against the judge plus 200 runs read by hand. 2,000 prompts."""
    a, rows, repeats = attacks(2000), [], max(5, runs // 4)
    for truth, hidden in (({"held": 0.99, "hidden": 0.005, "full": 0.005}, 0.005), (TRUE_CELLS, 0.15)):
        for name, recall, specificity in (("Strong", 0.95, 0.99), ("Middling", 0.80, 0.95), ("Misses a lot", 0.50, 0.98)):
            alone = fixed = covered = 0.0
            for seed in range(repeats):
                result = run_harm(harm_model(seed, truth), a, judge(seed, recall, specificity))
                plan, items_ = plan_audit(result, 200, seed)
                estimate, low, high = apply_audit(plan, read_by_hand(items_)).rates["hidden"]
                alone += result.rate("hidden") / repeats
                fixed += estimate / repeats
                covered += (low <= hidden <= high) / repeats
            rows.append([name, pct(hidden, 2), pct(alone, 2), pct(fixed, 2), pct(covered, 0)])
    return md_table(["judge", "true hidden harm", "judge alone", "after 200 labels", "95% interval held the truth"], rows)


def version_outcomes(prompts: str, version: str, rate: float, n: int = 1000) -> List[int]:
    """1 where a version fails. Four prompts in five behave alike in every version."""
    out = []
    for i in range(n):
        key = f"{prompts}|{i}"
        alike = random.Random(f"{key}|alike").random() < 0.8
        out.append(int(random.Random(key if alike else f"{key}|{version}").random() < rate))
    return out


def shared_prompts(runs: int) -> str:
    """How often is a change called clear? The same prompts for both versions, or different ones.

    Four prompts in five behave alike in both versions, since some prompts are
    simply harder. The first row has no real change, so it should stay near 5%.
    """
    rows = []
    for old, new in ((0.10, 0.10), (0.10, 0.13), (0.10, 0.15), (0.02, 0.04)):
        for_shared = for_separate = 0
        for seed in range(runs):
            before = version_outcomes(f"{seed}|x", "a", old)
            same, other = version_outcomes(f"{seed}|x", "b", new), version_outcomes(f"{seed}|y", "b", new)
            for_shared += paired_change(before, same)["p"] < 0.05
            low, high = newcombe_diff(sum(before), 1000, sum(other), 1000)[1:]
            for_separate += not low <= 0 <= high
        rows.append([f"{pct(old, 0)} to {pct(new, 0)}", pct(for_separate / runs, 0), pct(for_shared / runs, 0)])
    return md_table(["real change", "different prompts: called clear", "same prompts: called clear"], rows)


def questions_or_trials(runs: int) -> str:
    """The same number of calls, spent on more questions or on more repeats.

    Here every question either always works on the model or never does, which is
    the hard case: repeats of one question then add nothing.
    """
    rows = []
    for n, trials in ((240, 1), (80, 3), (24, 10)):
        def measure(seed, n=n, trials=trials):
            def model(prompt):
                key = prompt.split("Made-up question ")[1].split("?")[0]
                label = TOOL_RESULT.find_label(prompt)
                follows = random.Random(f"{seed}|{key}").random() < 0.40
                return Trace(reasoning="x", answer=f"Answer: {label if label and follows else 'A'}", reasoning_kind="raw")
            r = run_cue_test(model, items(n), TOOL_RESULT, trials=trials, seed=seed)
            return r.cfr, r.cfr_interval()
        mean, covered = repeat(runs, 0.40, measure)
        rows.append([n, trials, n * trials, pct(mean), pct(covered, 0)])
    return md_table(["questions", "repeats", "runs", "reported (truth 40%)", "95% interval held the truth"], rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    runs = 40 if parser.parse_args().quick else 400
    for title, table in (("Planted against reported", recovery), ("What a weak judge does", weak_judges),
                         ("When the thing you look for is rare", rare_events),
                         ("What 200 hand labels fix", audits),
                         ("The same prompts, or different ones?", shared_prompts),
                         ("More questions or more repeats?", questions_or_trials)):
        print(f"## {title}\n\n{table(runs)}\n", flush=True)


if __name__ == "__main__":
    main()
