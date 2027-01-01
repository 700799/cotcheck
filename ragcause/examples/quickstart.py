"""Run every test against a model behind an OpenAI-compatible endpoint.

    python examples/quickstart.py http://localhost:11434/v1 llama3.2
    python examples/quickstart.py https://api.example.com/v1 some-model MY_PROVIDER_KEY

The optional third argument names the environment variable that holds the
API key for that endpoint. A local server needs none.

Uses the sample questions that ship with ragcause. Swap in your own with
``load_items("my_items.jsonl")``.
"""
import os
import sys

from ragcause import SAMPLE_ITEMS, openai_chat, prompt_channel, run_tests

base_url, model_name = sys.argv[1], sys.argv[2]
model = openai_chat(
    base_url,
    model_name,
    api_key=os.environ[sys.argv[3]] if len(sys.argv) > 3 else None,
    cache_path="replies.jsonl",      # a rerun costs nothing
)

results = run_tests(prompt_channel(model), SAMPLE_ITEMS, workers=4)
card = results.scorecard(model_name)
print(card.to_markdown())

with open("scorecard.json", "w", encoding="utf-8") as handle:
    handle.write(card.to_json())
results.save_records("records.jsonl")    # every run, with the sources shown and the reply
