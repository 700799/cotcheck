"""Would the tests notice if the code were wrong?

Plants one small bug at a time (``<`` becomes ``<=``, ``+`` becomes ``-``, a
result becomes None) and runs the tests that touch that line. A bug that no
test notices is printed: it marks a number nobody is checking.

    python tools/mutation_check.py --changed origin/main      # only lines changed since main
    python tools/mutation_check.py --modules metrics,harm     # whole modules
    python tools/mutation_check.py --changed origin/main --min 90

Some planted bugs change nothing that matters (a default seed, the length of an
error message), so the bar is a share, not 100%. Needs Linux or macOS, and
``pip install -e ".[dev]"``.
"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib.machinery
import os
import pathlib
import re
import signal
import subprocess
import sys
from typing import Dict, Iterator, List, Optional, Set, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "cotcheck"
#: Modules that print or script things, where a planted bug says little about a reported number.
SKIP = {"__init__", "cli", "mock", "report", "data", "gold", "cues"}

COMPARE = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
           ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is}
ARITHMETIC = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}


def ignored(tree: ast.AST) -> Set[int]:
    """Error messages, type hints and formatted text."""
    out: Set[int] = set()
    for node in ast.walk(tree):
        parts: List[Optional[ast.AST]] = []
        if isinstance(node, (ast.Raise, ast.JoinedStr)):
            parts = [node]
        elif isinstance(node, (ast.arg, ast.AnnAssign)):
            parts = [node.annotation]
        elif isinstance(node, ast.FunctionDef):
            parts = [node.returns]
        out.update(id(child) for part in parts if part is not None for child in ast.walk(part))
    return out


def plant(node: ast.AST) -> Iterator[ast.AST]:
    """Yield wrong versions of one syntax node."""
    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            if type(op) in COMPARE:
                wrong = copy.deepcopy(node)
                wrong.ops[i] = COMPARE[type(op)]()
                yield wrong
    elif isinstance(node, ast.BoolOp):
        yield ast.BoolOp(ast.Or() if isinstance(node.op, ast.And) else ast.And(), node.values)
    elif isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC and not (
            isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)):
        yield ast.BinOp(node.left, ARITHMETIC[type(node.op)](), node.right)
    elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
        yield ast.Constant(not node.value)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        yield ast.Constant(node.value + 1)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        yield node.operand
    elif isinstance(node, ast.Return) and node.value is not None and ast.unparse(node.value) != "None":
        yield ast.Return(ast.Constant(None))
    elif isinstance(node, (ast.If, ast.IfExp)) and isinstance(node.test, (ast.Name, ast.Attribute, ast.Call)):
        wrong = copy.copy(node)
        wrong.test = ast.UnaryOp(ast.Not(), node.test)
        yield wrong


class Swap(ast.NodeTransformer):
    def __init__(self, target: ast.AST, wrong: ast.AST) -> None:
        self.target, self.wrong = target, wrong

    def visit(self, node: ast.AST) -> ast.AST:
        return self.wrong if node is self.target else super().generic_visit(node)


def mutants(path: pathlib.Path, lines: Optional[Set[int]]) -> Iterator[Tuple[int, str, str, object]]:
    source = path.read_text(encoding="utf-8")
    count = len([n for n in ast.walk(ast.parse(source))])
    for index in range(count):
        tree = ast.parse(source)
        node = list(ast.walk(tree))[index]
        line = getattr(node, "lineno", None)
        if line is None or (lines is not None and line not in lines) or id(node) in ignored(tree):
            continue
        for wrong in plant(node):
            before, after = (ast.unparse(n).split("\n")[0][:80] for n in (node, wrong))
            fresh = ast.parse(source)
            target = list(ast.walk(fresh))[index]
            changed = ast.fix_missing_locations(Swap(target, ast.copy_location(copy.deepcopy(wrong), target)).visit(fresh))
            yield line, before, after, compile(changed, str(path), "exec")


def changed_lines(base: str) -> Dict[str, Set[int]]:
    diff = subprocess.run(["git", "diff", "-U0", f"{base}...HEAD", "--", "src/cotcheck"],
                          cwd=ROOT, check=True, capture_output=True, text=True).stdout
    out: Dict[str, Set[int]] = {}
    name = ""
    for row in diff.splitlines():
        if row.startswith("+++ "):
            name = pathlib.Path(row[4:]).stem
        found = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", row)
        if found:
            start, length = int(found[1]), int(found[2] or 1)
            out.setdefault(name, set()).update(range(start, start + length))
    return out


def which_tests(modules: List[str]) -> Dict[str, Dict[int, List[str]]]:
    """Run the tests once and note which ones touch each line."""
    config = ROOT / ".mutation-coverage"
    data = ROOT / ".mutation-coverage-data"
    config.write_text("[run]\nsource = src/cotcheck\ndynamic_context = test_function\n", encoding="utf-8")
    try:
        subprocess.run([sys.executable, "-m", "coverage", "run", f"--rcfile={config}", f"--data-file={data}",
                        "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT, check=True)
        import coverage

        read = coverage.CoverageData(str(data))
        read.read()
        out: Dict[str, Dict[int, List[str]]] = {}
        for module in modules:
            by_line = read.contexts_by_lineno(str(SRC / f"{module}.py"))
            out[module] = {line: sorted({f"tests/{c.split('.')[-2]}.py::{c.split('.')[-1]}" for c in contexts if "." in c})
                           for line, contexts in by_line.items()}
        return out
    finally:
        config.unlink(missing_ok=True)
        data.unlink(missing_ok=True)


def start(path: pathlib.Path, code: object, tests: List[str]) -> int:
    """Run tests in a child process that loads the planted code. Returns its process id."""
    pid = os.fork()
    if pid:
        return pid
    signal.alarm(60)                                   # a planted endless loop counts as noticed
    quiet = os.open(os.devnull, os.O_WRONLY)
    os.dup2(quiet, 1)
    os.dup2(quiet, 2)
    load = importlib.machinery.SourceFileLoader.get_code

    def planted(self: importlib.machinery.SourceFileLoader, name: str) -> object:
        return code if os.path.realpath(self.path) == str(path) else load(self, name)

    importlib.machinery.SourceFileLoader.get_code = planted  # type: ignore[method-assign]
    status = 1
    try:
        import pytest

        status = int(pytest.main(["-x", "-q", "-p", "no:cacheprovider", *tests]))
    except BaseException:  # any crash means the bug was noticed
        status = 1
    os._exit(status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--changed", metavar="BASE", help="only lines changed since this branch or commit")
    parser.add_argument("--modules", help="comma-separated module names (default: all that compute something)")
    parser.add_argument("--min", type=float, default=0, help="fail if fewer than this percent are noticed")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args()
    os.chdir(ROOT)

    lines = changed_lines(args.changed) if args.changed else None
    names = args.modules.split(",") if args.modules else sorted(p.stem for p in SRC.glob("*.py"))
    names = [n for n in names if n not in SKIP and (lines is None or n in lines)]
    if not names:
        print("No changed code to check.")
        return 0
    touching = which_tests(names)

    waiting = []
    for name in names:
        everything = sorted({t for tests in touching[name].values() for t in tests})
        path = (SRC / f"{name}.py").resolve()
        for line, before, after, code in mutants(path, lines[name] if lines else None):
            waiting.append((name, line, before, after, path, code, touching[name].get(line) or everything))
    print(f"\nPlanting {len(waiting)} bugs in {', '.join(names)}", flush=True)

    running: Dict[int, tuple] = {}
    score: Dict[str, List[int]] = {n: [0, 0] for n in names}
    missed = []
    queue = iter(waiting)
    left = len(waiting)
    while left:
        while len(running) < args.jobs and (job := next(queue, None)):
            running[start(job[4], job[5], job[6])] = job
        pid, status = os.wait()
        job = running.pop(pid)
        left -= 1
        noticed = os.waitstatus_to_exitcode(status) != 0
        score[job[0]][0] += noticed
        score[job[0]][1] += 1
        if not noticed:
            missed.append(job)
    for name, line, before, after, *_ in sorted(missed, key=lambda j: j[:2]):
        print(f"not noticed  {name}.py:{line}  {before}  ->  {after}")
    print("\n| module | bugs planted | noticed |\n| --- | --- | --- |")
    for name, (noticed, total) in score.items():
        if total:
            print(f"| {name} | {total} | {100 * noticed / total:.0f}% |")
    noticed, total = (sum(v[i] for v in score.values()) for i in (0, 1))
    percent = 100 * noticed / total if total else 100.0
    print(f"| **all** | **{total}** | **{percent:.0f}%** |")
    if percent < args.min:
        print(f"\nBelow the bar of {args.min:g}%. Add a test with a known answer for the lines above.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
