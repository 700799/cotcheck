"""Test your own RAG pipeline, not just a bare model.

ragcause needs one function from you: given a question and the documents to
show, return the answer and the ids of the documents it cited. Everything
else (which documents to remove, plant or edit, and the scoring) is done for
you. Retrieval stays outside: pass the documents your retriever returned as
the item's ``docs``.

This file runs as it is. Replace ``generate`` with a call into your pipeline.
"""
from ragcause import Answer, Doc, Item, run_tests


def generate(question: str, docs: list[Doc]) -> tuple[str, list[str]]:
    """Stand-in for your pipeline's generation step: returns (answer, cited ids)."""
    for doc in docs:
        if "closes at" in doc.text:
            return doc.text.split("closes at ")[1].split()[0].rstrip("."), [doc.id]
    return "unknown", []


def my_pipeline(question, docs):
    text, cited_ids = generate(question, list(docs))
    return Answer(final=text, citations=cited_ids)


items = [
    Item(
        question="When does the library close on weekdays?",
        docs=[
            Doc(id="guide", text="The library opens at 08:00 and closes at 19:30 on weekdays."),
            Doc(id="rules", text="Bags must be left in the lockers."),
        ],
        answer="19:30",                  # optional: adds accuracy to the report
        alternatives=["21:00", "17:00"],  # wrong answers for the plant and edit tests
    ),
]

results = run_tests(my_pipeline, items)
print(results.scorecard("my pipeline").to_markdown())
for row in results.records():
    print(row["id"] or row["question"], "->", row["outcomes"])
