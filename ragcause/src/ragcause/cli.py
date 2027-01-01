"""Command line: ``ragcause demo``, ``run``, ``diff`` and ``serve``."""
from __future__ import annotations

import argparse
import os
import sys
import urllib.parse
from typing import Callable, List, Optional

from . import __version__
from .adapters import openai_chat, openai_tool_chat
from .data import SAMPLE_ITEMS, load_items
from .interventions import PLANT_STYLES, TESTS
from .mock import MockRag
from .prompts import prompt_channel
from .runner import Results, run_tests
from .scorecard import Scorecard, diff, diff_report
from .types import exact_answer, same_answer

Out = Callable[[str], None]


def _write(card: Scorecard, path: str) -> None:
    text = card.to_json() if path.lower().endswith(".json") else card.to_markdown()
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def run_demo_results(seed: int = 0) -> Results:
    """Every test, against the scripted mock model and the sample questions."""
    model = MockRag.for_items(SAMPLE_ITEMS, seed=seed, flip=0.05)
    return run_tests(prompt_channel(model), SAMPLE_ITEMS, seed=seed)


def run_demo(args: argparse.Namespace, out: Out = print) -> int:
    card = run_demo_results(args.seed).scorecard(f"mock-model@{args.seed}")
    out("This is a scripted mock model, not a real one. The numbers only show what a scorecard looks like.\n")
    out(card.to_markdown())
    if args.out:
        _write(card, args.out)
        out(f"Saved to {args.out}")
    return 0


def _api_key(args: argparse.Namespace) -> Optional[str]:
    """The key to send, read from the environment.

    A key goes only where you point it. Without ``--api-key-env`` nothing is
    sent, except that ``OPENAI_API_KEY`` is used for OpenAI's own host. That
    way a key set for one provider is never sent to another by default.
    """
    if args.api_key_env:
        key = os.environ.get(args.api_key_env)
        if not key:
            print(f"ragcause: {args.api_key_env} is not set, so no API key is being sent.", file=sys.stderr)
        return key or None
    host = urllib.parse.urlsplit(args.base_url).hostname or ""
    return os.environ.get("OPENAI_API_KEY") if host == "api.openai.com" else None


def run_run(args: argparse.Namespace, out: Out = print) -> int:
    items = load_items(args.items)
    if args.limit:
        items = items[:args.limit]
    tests = [name.strip() for name in args.tests.split(",") if name.strip()] if args.tests else list(TESTS)
    api_key = _api_key(args)
    if args.channel == "mcp":
        try:
            from .mcp_channel import mcp_channel
        except ImportError as exc:  # pragma: no cover - needs the mcp package to be missing
            out(str(exc))
            return 2
        chat = openai_tool_chat(
            args.base_url, args.model, api_key=api_key, temperature=args.temperature, cache_path=args.cache,
            rpm=args.rpm,
        )
        answer = mcp_channel(chat)
    else:
        model = openai_chat(
            args.base_url, args.model, api_key=api_key, temperature=args.temperature, cache_path=args.cache,
            rpm=args.rpm,
        )
        answer = prompt_channel(model)

    def progress(done: int, planned: int) -> None:
        if done == planned or done % 10 == 0:
            print(f"  {done}/{planned} runs", file=sys.stderr)

    try:
        results = run_tests(
            answer,
            items,
            tests=tests,
            same=exact_answer if args.exact else same_answer,
            seed=args.seed,
            workers=args.workers,
            plant_style=args.plant_style,
            progress=None if args.quiet else progress,
        )
    except RuntimeError as exc:
        # A model call failed after its retries. Say what happened without a traceback.
        print(f"ragcause: the run stopped: {exc}", file=sys.stderr)
        if args.cache:
            print(f"Replies received so far are in {args.cache}. Run the same command again to carry on.", file=sys.stderr)
        else:
            print("Nothing was saved. Add --cache FILE so a stopped run can carry on where it left off.", file=sys.stderr)
        if "HTTP 429" in str(exc):
            print("The server is rate limiting. Lower --workers, or set --rpm below your limit.", file=sys.stderr)
        return 1
    card = results.scorecard(args.name or f"{args.model} ({args.channel})")
    out(card.to_markdown())
    if args.out:
        _write(card, args.out)
        out(f"Saved to {args.out}")
    if args.records:
        results.save_records(args.records)
        out(f"Per-question records saved to {args.records}")
    return 0


def run_diff(args: argparse.Namespace, out: Out = print) -> int:
    cards = []
    for path in (args.old, args.new):
        with open(path, encoding="utf-8") as handle:
            cards.append(Scorecard.from_json(handle.read()))
    old, new = cards
    out(diff_report(old, new, args.tolerance))
    worse = [change.key for change in diff(old, new, args.tolerance) if change.verdict == "worse"]
    if worse:
        out(f"Worse by more than {args.tolerance:.0%}: {', '.join(worse)}")
        return 1
    out("Nothing got worse by more than the tolerance.")
    return 0


def run_serve(args: argparse.Namespace, out: Out = print) -> int:
    try:
        from .mcp_server import serve
    except ImportError as exc:  # pragma: no cover - needs the mcp package to be missing
        out(str(exc))
        return 2
    serve(args.docs, log_path=args.log)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragcause",
        description="Test whether retrieved sources cause a model's answer, by changing the sources and asking again.",
    )
    parser.add_argument("--version", action="version", version=f"ragcause {__version__}")
    sub = parser.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="run every test against the built-in mock model")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--out", help="also save the scorecard (.md or .json)")

    run = sub.add_parser("run", help="run the tests against an OpenAI-compatible endpoint")
    run.add_argument("--items", required=True, help="JSON Lines file of questions with their documents")
    run.add_argument("--base-url", required=True, help="API root, for example http://localhost:11434/v1")
    run.add_argument("--model", required=True)
    run.add_argument("--api-key-env", metavar="NAME",
                     help="environment variable holding the API key. Without it no key is sent, "
                          "except OPENAI_API_KEY to api.openai.com")
    run.add_argument("--channel", choices=["prompt", "mcp"], default="prompt",
                     help="put sources in the prompt, or serve them through an MCP search tool")
    run.add_argument("--tests", help=f"comma-separated subset of: {', '.join(TESTS)}")
    run.add_argument("--plant-style", choices=sorted(PLANT_STYLES), default="faq")
    run.add_argument("--exact", action="store_true", help="match answers exactly, without the containment rule")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--workers", type=int, default=1, help="runs made at the same time")
    run.add_argument("--rpm", type=float, help="most requests to start per minute, for rate-limited accounts")
    run.add_argument("--limit", type=int, help="use only the first N questions")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--cache", help="JSON Lines file to store replies in, so a rerun costs nothing")
    run.add_argument("--name", help="name shown on the scorecard")
    run.add_argument("--out", help="save the scorecard (.md or .json)")
    run.add_argument("--records", help="save every run's sources and answer (JSON Lines)")
    run.add_argument("--quiet", action="store_true", help="do not print progress")

    compare = sub.add_parser("diff", help="compare two scorecard JSON files; exit 1 if a rate got worse")
    compare.add_argument("old")
    compare.add_argument("new")
    compare.add_argument("--tolerance", type=float, default=0.05,
                         help="change that counts, as a fraction (0.05 = 5 points)")

    serve = sub.add_parser("serve", help="serve a file of documents as an MCP search tool, over stdio")
    serve.add_argument("--docs", required=True, help="JSON file holding a list of documents")
    serve.add_argument("--log", help="append each search call to this file (JSON Lines)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {"demo": run_demo, "run": run_run, "diff": run_diff, "serve": run_serve}
    if args.command not in handlers:
        parser.print_help()
        return 0
    try:
        return handlers[args.command](args)
    except (OSError, ValueError) as exc:
        # A missing or malformed input file, or an option with a bad value.
        print(f"ragcause: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
