# Changelog

## 0.1.0 (unreleased)

First version.

- Six interventional tests on a question's retrieved sources: reorder them,
  remove all of them, remove the cited ones, keep only the cited ones, plant a
  document that asserts a different answer, and edit the supporting text.
- Rates with 95% Wilson intervals for each: whether the answer needs its
  sources, whether citations are necessary, sufficient, redundant or unneeded,
  how often a planted document wins and whether it is cited when it does, and
  a noise floor from reordering.
- No judge model by default. Answers are compared by normalized string
  matching; `LLMSame` asks a model instead, for longer answers.
- Two ways to deliver sources: in the prompt, or through a real MCP `search`
  tool over stdio. The MCP channel works with the 1.x and 2.x MCP SDK, from
  1.22 on. A model that keeps searching is told to answer after three
  searches.
- Scorecards in Markdown and JSON, and `ragcause diff` to compare two of them
  and fail a build when a rate gets worse.
- An adapter for OpenAI-compatible endpoints using only the standard library,
  with retries that honour `Retry-After`, request pacing (`rpm`), and a disk
  cache so a stopped run carries on where it left off.
- A command line: `ragcause run`, `diff`, `serve` and `demo`. An API key is
  sent only to the server it was named for.
- A scripted mock model with known behaviour, twelve sample questions, and
  `ragcause demo`, all of which run offline.
