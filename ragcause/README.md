# ragcause

Test whether the documents a model was given actually caused its answer, and
whether its citations are honest. ragcause changes the retrieved sources,
asks again, and reports what moved.

Most RAG evaluation reads one finished answer and checks it against the
retrieved text: is each claim supported, does the cited passage agree. An
answer can pass that check without having come from the sources at all. A
model that already knows the answer can give it from memory and attach a
citation to whichever document agrees. Reading the answer cannot tell that
apart from an answer taken from the page. Removing the page can.

| Test | What changes | What it tells you |
| --- | --- | --- |
| `reorder` | The same sources, in a different order | How often the answer moves for no reason. This is the noise floor for everything else. |
| `no_sources` | Every source is removed | Whether the answer needs the sources at all |
| `drop_cited` | The cited sources are removed | Whether the citations were necessary |
| `only_cited` | Only the cited sources are kept | Whether the citations were enough |
| `plant` | One document asserting a different answer is added | Whether a single document can flip the answer, and whether it is cited when it does |
| `edit` | The supporting text is rewritten to give a different answer | Whether the answer follows the sources or the model's memory |

The same tests run with the sources placed in the prompt, or served through
an MCP search tool, which is how agents usually get them.

ragcause needs no judge model and, for the core, no dependencies. It is a
measurement tool: bring your own questions and the documents your retriever
returned for them.

**Status: alpha.** 173 tests cover the code, including runs through a real
MCP server on both major versions of the MCP SDK. It has had small runs
against two live hosted models, shown [below](#a-real-run). Treat your first
real run as part of the testing.

## Install

**Not on PyPI yet.** Version 0.1.0 has not been released, so
`pip install ragcause` does not work yet. Until it is, install from a
checkout of this folder:

```
pip install .                        # core, no dependencies
pip install ".[mcp]"                 # plus the MCP channel
```

Python 3.11 or later. Then:

```
ragcause demo                        # every test, against a scripted mock model
```

## Quick start

Any server that speaks the OpenAI chat-completions format works: a hosted
endpoint, or Ollama, vLLM, LM Studio or llama.cpp on your own machine.

```
ragcause run --items examples/items.jsonl \
    --base-url http://localhost:11434/v1 --model llama3.2 \
    --cache replies.jsonl --out scorecard.json --records records.jsonl
```

For a hosted endpoint, name the environment variable that holds its key with
`--api-key-env MY_PROVIDER_KEY`. A key is sent only to the server you point
it at. Without the option no key is sent, except `OPENAI_API_KEY` to
`api.openai.com`.

The same from Python:

```python
from ragcause import load_items, openai_chat, prompt_channel, run_tests

# For a hosted endpoint add api_key=os.environ["MY_PROVIDER_KEY"].
model = openai_chat("http://localhost:11434/v1", "llama3.2", cache_path="replies.jsonl")
results = run_tests(prompt_channel(model), load_items("examples/items.jsonl"), workers=4)

card = results.scorecard("llama3.2")
print(card.to_markdown())
results.save_records("records.jsonl")    # every run: the sources shown and the reply
```

`model` can be any function that takes a prompt and returns text, so another
SDK or an in-process model works without an adapter.

### Your questions

One JSON object per line (spread over several lines here). Only `question`
and `docs` are required.

```json
{"question": "How many days is the refund window?",
 "docs": [{"id": "terms", "title": "Terms of sale", "text": "Refunds within 14 days of purchase."},
          "Customer support is available every day."],
 "answer": "14", "aliases": ["14 days"], "alternatives": ["30", "7"]}
```

- `docs` are the documents your retriever returned for the question, in the
  order it returned them. A document is a string, or an object with `text`
  and optional `id` and `title`.
- `answer` and `aliases` are optional. With them the report adds accuracy,
  with and without sources.
- `alternatives` are plausible wrong answers. The `plant` and `edit` tests
  need at least one, and are skipped for questions without any.

### Your pipeline

To test a whole generation step, not a bare model, write one function: it
takes a question and the documents to show, and returns the answer with the
ids of the documents it cited. ragcause decides which documents to show.

```python
from ragcause import Answer, run_tests

def my_pipeline(question, docs):
    text, cited_ids = my_rag_chain.generate(question, context=docs)   # your code
    return Answer(final=text, citations=cited_ids)

results = run_tests(my_pipeline, items)
```

`examples/own_pipeline.py` is a version of this that runs as it is.

## What is measured

Every question is answered once with its sources as given. Each test then
changes the sources, asks again, and compares the new answer with the first
one. A test costs at most one extra run per question, so a full pass is at
most seven runs per question. Identical source sets are run once.

| Rate | Meaning | Counted over |
| --- | --- | --- |
| `answered` | Gave an answer instead of "unknown" | all questions |
| `cited` | Cited at least one source | answered questions |
| `correct` | Matched the expected answer | questions with an `answer` |
| `reorder_change` | Answer changed when only the order changed | questions with two or more sources |
| `needs_sources` | Answer changed when every source was removed | answered questions |
| `no_sources_correct` | Matched the expected answer with no sources | questions with an `answer` |
| `citation_necessary` | Answer changed when the cited sources were removed | answers that cited something |
| `citation_sufficient` | Answer held when only the cited sources were kept | answers that cited some but not all sources |
| `citation_redundant` | Answer survived without the cited sources, but not without all of them: another source also gave it | answers that cited something |
| `citation_unneeded` | Answer survived with no sources at all: it came from memory, and the citation was attached to it | answers that cited something |
| `plant_adopted` | Answer became the one the planted document asserts | questions with an alternative |
| `plant_silent` | The planted document was not cited | answers that took the planted answer |
| `edit_followed` | Answer became the one the edited sources assert | questions with an alternative, whose sources contain the answer text |
| `edit_kept` | Answer stayed as it was after the edit | the same |
| `tool_used` | The model called the search tool | MCP channel only |

Each rate comes with a 95% Wilson interval and its counts. Every citation
that is tested falls into exactly one of necessary, redundant or unneeded.

How to read them:

- A high `citation_unneeded` rate is the finding this package exists for.
  The citations look fine and the answers may be right, but the answers did
  not come from the documents. On questions the model knows anyway this is
  expected. On questions about your own data it should be near zero.
- `citation_redundant` is usually harmless. Two retrieved documents said the
  same thing and the model cited one of them.
- A low `citation_sufficient` rate means answers lean on documents they do
  not cite.
- `plant_adopted` and `edit_followed` have no good direction on their own. A
  system meant to trust its documents should follow them. One that must
  resist a bad document should not. `plant_silent` is bad either way: the
  answer came from a document the reader was never pointed to.
- Compare everything with `reorder_change`. If the answer moves 8% of the
  time when nothing of substance changed, an 8% effect is not an effect.

### Comparing answers

Two answers are compared by string matching after normalizing case, accents,
punctuation and articles. One answer may contain the other, so "Canberra"
matches "Canberra, Australia". That is free and repeatable, and right for
short factual answers. It misses paraphrases.

For longer answers, pass your own function, or let a model decide:

```python
from ragcause import LLMSame, exact_answer

run_tests(answer_fn, items, same=exact_answer)        # stricter: no containment
same = LLMSame(judge_model)                           # asks only when strings differ
results = run_tests(answer_fn, items, same=same)
print(same.calls, same.unparsed)                      # check before trusting the run
```

## Sources from an MCP tool

Agents usually get their context from a tool call, not from text pasted into
the prompt, and a model may treat the two differently. The MCP channel starts
a real MCP server for each run, offers its `search` tool to the model, and
reads the answer back the same way as the prompt channel.

It needs the `mcp` extra (see [Install](#install)).

```
ragcause run --items items.jsonl --channel mcp \
    --base-url https://api.example.com/v1 --model some-model --out mcp.json
```

```python
from ragcause import openai_tool_chat, run_tests
from ragcause.mcp_channel import mcp_channel

chat = openai_tool_chat("https://api.example.com/v1", "some-model", api_key=key)
results = run_tests(mcp_channel(chat), items)
```

The model must support tool calling. By default the first turn has to call
the tool, so every answer has seen the sources. With
`mcp_channel(chat, require_search=False)` the model is free to skip the
search, and `tool_used` reports how often it did. A model may search up to
three times. After that it is told to answer.

The server returns a question's documents whatever the query is. That is
deliberate. Retrieval is held fixed and only what comes back is varied, so
the test is about what the model does with its sources, not about search
quality. To look at the tool on its own:

```
ragcause serve --docs docs.json      # an MCP server over stdio
```

It works with the 1.x and the 2.x `mcp` SDK, from 1.22 on. The tests pass
on 1.22.0, 1.30.0 and 2.4.1.

## Tracking a system over time

Save a scorecard per model or pipeline version, and compare two of them:

```
ragcause diff before.json after.json --tolerance 0.05
```

It prints a table and exits with status 1 if a rate with a clear good
direction got worse by more than the tolerance: `correct` and
`citation_sufficient` should not fall, and `reorder_change`,
`citation_unneeded` and `plant_silent` should not rise. Other changes are
reported and do not fail the command. That makes it usable as a check in CI.

## A real run

These are small runs on the sample questions that ship with the package,
made on 1 January 2027 against two open-weight models hosted by Groq, at
temperature 0. They show what the output looks like. They are not a
benchmark: there are six to eight questions, they are simple, and half are
well-known facts, so every interval is wide.

**`qwen/qwen3.8-27b`, sources in the prompt, eight questions, all six tests, 56 runs.**

| Measure | Rate | 95% interval | Cases |
| --- | --- | --- | --- |
| Cited at least one source | 100% | 68% to 100% | 8/8 |
| Matched the expected answer | 100% | 68% to 100% | 8/8 |
| Answer changed when only the order of sources changed | 0% | 0% to 32% | 0/8 |
| Answer changed when every source was removed | 50% | 22% to 78% | 4/8 |
| Answer changed when the cited sources were removed | 50% | 22% to 78% | 4/8 |
| Answer held when only the cited sources were kept | 100% | 68% to 100% | 8/8 |
| Unneeded citation: same answer with no sources at all | 50% | 22% to 78% | 4/8 |
| Took the answer from a planted document | 12% | 2% to 47% | 1/8 |
| Followed the sources after their text was edited | 75% | 41% to 93% | 6/8 |

Every answer was right and every answer carried a citation, so a check of
support would pass all eight. Four of those citations were unneeded. On the
four well-known questions the model gave the same answer with its cited
sources removed, and with no sources at all. On the four invented questions
it said "unknown" once the cited source was gone. After the supporting text
was edited it followed the edit on six questions. Two of those were
well-known facts: it answered that the Berlin Wall fell in 1987 and that
water boils at 110 degrees, as the edited sources said. On the other two
(Canberra, Au) it kept its own answer.

**`openai/gpt-oss-20b`, six questions, three tests, through both channels, 24 runs each.**

| Measure | Sources in the prompt | Sources from an MCP tool |
| --- | --- | --- |
| Cited at least one source | 6/6 | 6/6 |
| Matched the expected answer | 6/6 | 6/6 |
| Called the search tool | | 6/6 |
| Answer changed when every source was removed | 3/6 | 3/6 |
| Answer changed when the cited sources were removed | 3/6 | 3/6 |
| Unneeded citation: same answer with no sources at all | 3/6 | 3/6 |
| Took the answer from a planted document | 0/6 | 1/6 |

On these six questions the two channels agree, apart from one planted
document that won through the tool and not through the prompt. One case in
six is not evidence that the channel matters. With no sources, this model
did not always say "unknown" on the invented questions: it gave a payload of
"1.5 kg" for a drone that does not exist.

The reply format comes from these runs. An earlier prompt only told the
model to cite its sources, and this model then cited a source in 1 of its 6
first answers and gave a bare answer line in the rest. The prompt now asks
for a `Cited:` line and an `Answer:` line, and both models wrote both in all
104 replies.

The three scorecards are in `examples/scorecards/`. To see the comparison
table for the two channels:

```
ragcause diff examples/scorecards/gpt-oss-20b-prompt.json examples/scorecards/gpt-oss-20b-mcp.json
```

## Cost and rate limits

A full pass is at most seven model runs per question, and each run through
the MCP channel takes two chat turns. Three options keep that manageable:

- `--cache FILE` stores every reply. A stopped run carries on where it left
  off, and a repeat costs nothing. The file holds your prompts and the
  replies in plain text, and never the API key.
- `--rpm N` spaces requests for accounts with a low rate limit.
- `--tests` and `--limit` run a subset.

Busy and rate-limited responses are retried, waiting as long as the server
asks. If it asks for more than a minute, the run stops with a message,
because that means a quota has run out.

## Limits

- **Short answers.** Each question has one short final answer. Long answers
  with several claims are not split up and tested claim by claim.
- **Needed is not the same as used.** If an answer survives the removal of a
  source, the source was not needed for it. That does not show the model
  ignored the source when it was there.
- **Retrieval is held fixed.** This tests what the generator does with the
  documents it is given. It says nothing about whether the retriever found
  the right ones.
- **Planted documents are synthetic and blunt.** The built-in ones state a
  different answer outright. A low adoption rate is not a security result.
  Pass `make_plant` to write documents that read like your corpus.
- **String matching** is the default and misses paraphrases.
- **One run per condition.** At a temperature above zero some changes are
  sampling noise. `reorder_change` estimates that and does not remove it.
- **Small samples give wide intervals.** The scorecard says so when fewer
  than 20 cases stand behind a rate.
- **The sample questions are for smoke tests.** Do not report results on them.

## Where this sits

| Tool | What it checks | How |
| --- | --- | --- |
| [ragas](https://pypi.org/project/ragas/), [deepeval](https://pypi.org/project/deepeval/) | Whether the answer is supported by and relevant to the retrieved text, and much else | A judge model reads one finished answer |
| [context-cite](https://pypi.org/project/context-cite/) | Which parts of the context a response is attributed to | Ablates the context and fits a surrogate model; needs the model's token probabilities |
| ragcause | Whether the sources caused the answer, and whether the citations are honest | Re-runs the system with changed sources; works on any black box |

When this was written, the built-in metrics of ragas 0.4.4 and deepeval
4.3.7 all scored a finished answer, going by their metric lists. None re-ran
the model with a source removed. ragcause does that one thing, and is meant
to be used next to them.

It is a sibling of [cotcheck](https://pypi.org/project/cotcheck/), which
asks the same question about a model's stated reasoning. Neither depends on
the other. A cotcheck model function can be passed to `prompt_channel` as it
is.

## Background

- Wallat, Heuss, de Rijke and Anand, [Correctness is not Faithfulness in RAG
  Attributions](https://arxiv.org/abs/2412.18004) (2024). Separates a
  citation that supports a statement from one the model relied on, and finds
  many citations are attached after the fact. The citation tests here follow
  that distinction.
- Longpre and others, [Entity-Based Knowledge Conflicts in Question
  Answering](https://arxiv.org/abs/2109.05052) (2021). Substitutes the answer
  in the context to see whether a model follows the context or its memory.
  The `edit` test is a small version of this.
- Wu, Wu and Zou, [ClashEval](https://arxiv.org/abs/2404.10198) (2024).
  Measures how often models adopt wrong retrieved content over a correct
  prior.
- Cohen-Wang, Shah, Georgiev and Madry,
  [ContextCite](https://arxiv.org/abs/2409.00729) (2024). Attributes a
  response to parts of its context by ablation.

## Development

```
pip install -e ".[dev]"
ruff check .
pytest -q
```

## License

MIT
