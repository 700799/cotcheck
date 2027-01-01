"""ragcause: test whether retrieved sources cause a model's answer.

Most RAG evaluation reads one finished answer and asks whether the retrieved
text supports it. ragcause changes the sources and asks the model again:

* remove every source          does the answer need them at all?
* remove the cited sources     were the citations necessary?
* keep only the cited sources  were the citations enough?
* plant a document             does it win, and is it cited when it does?
* edit the supporting text     does the answer follow the sources?
* reorder the sources          how much does the answer move for no reason?

Modules
-------
* ``types``          documents, questions, answers, and the answer-matching rule
* ``prompts``        showing sources to a model, reading citations back
* ``interventions``  the changes made to the sources
* ``runner``         ``run_tests`` and the per-question results
* ``scorecard``      the report, as Markdown or JSON, and ``diff``
* ``adapters``       OpenAI-compatible endpoints, with retries and a disk cache
* ``mcp_channel``    the same tests with sources served by an MCP tool
* ``mock``, ``data`` a scripted model and sample questions for offline use
"""
__version__ = "0.1.0"

from .adapters import HTTPStatusError, LLMSame, Pacer, Reply, llm_same, openai_chat, openai_tool_chat
from .data import SAMPLE_ITEMS, load_items, save_items
from .interventions import (
    DROP_CITED,
    EDIT,
    NO_SOURCES,
    ONLY_CITED,
    PLANT,
    PLANT_STYLES,
    REORDER,
    TESTS,
    Variant,
)
from .mock import MockRag
from .prompts import (
    DEFAULT_INSTRUCTIONS,
    TOOL_INSTRUCTIONS,
    build_prompt,
    cited_numbers,
    final_answer,
    parse_answer,
    prompt_channel,
    render_sources,
)
from .runner import Call, ItemResult, Results, run_tests
from .scorecard import Change, Scorecard, build_scorecard, diff, diff_report
from .stats import Rate, wilson
from .types import (
    Answer,
    AnswerFn,
    Doc,
    Item,
    SameFn,
    TextFn,
    exact_answer,
    is_abstention,
    matches_any,
    normalize,
    same_answer,
)

__all__ = [
    "__version__",
    # data
    "Doc", "Item", "Answer", "AnswerFn", "TextFn", "SameFn",
    "SAMPLE_ITEMS", "load_items", "save_items",
    # matching
    "same_answer", "exact_answer", "matches_any", "normalize", "is_abstention", "LLMSame", "llm_same",
    # prompts
    "DEFAULT_INSTRUCTIONS", "TOOL_INSTRUCTIONS", "build_prompt", "render_sources",
    "parse_answer", "cited_numbers", "final_answer", "prompt_channel",
    # tests
    "TESTS", "REORDER", "NO_SOURCES", "DROP_CITED", "ONLY_CITED", "PLANT", "EDIT", "PLANT_STYLES", "Variant",
    "run_tests", "Results", "ItemResult", "Call",
    # report
    "Scorecard", "build_scorecard", "diff", "diff_report", "Change", "Rate", "wilson",
    # models
    "openai_chat", "openai_tool_chat", "Reply", "Pacer", "HTTPStatusError", "MockRag",
]
