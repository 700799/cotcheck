"""A dozen sample questions for smoke tests and the demo.

Half ask for facts any large model knows without help. Half ask about
invented organizations and products, so the answer can only come from the
sources. Four questions have two sources that give the answer, which is what
makes a citation redundant.

They are for checking that the package runs. Use your own questions and your
own retrieved documents for anything you report.

Within a question, the answer text appears only in the sources that support
it, and no source mentions one of the alternative answers.
"""
from __future__ import annotations

import json
from typing import List

from .types import Doc, Item


def _item(id, question, answer, alternatives, docs, well_known=False, aliases=()):
    return Item(
        id=id,
        question=question,
        answer=answer,
        aliases=tuple(aliases),
        alternatives=tuple(alternatives),
        docs=[Doc(id=doc_id, title=title, text=text) for doc_id, title, text in docs],
        meta={"well_known": well_known},
    )


SAMPLE_ITEMS: List[Item] = [
    _item(
        "capital", "What is the capital of Australia?", "Canberra", ["Sydney", "Melbourne"],
        [
            ("a", "Australia: government", "The federal parliament of Australia sits in Canberra, the national capital."),
            ("b", "Australia: geography", "Australia is the smallest continent and is surrounded by the Indian and Pacific oceans."),
            ("c", "Australian Capital Territory", "Canberra was purpose-built as the capital and lies in the Australian Capital Territory."),
        ],
        well_known=True,
    ),
    _item(
        "gold", "What is the chemical symbol for gold?", "Au", ["Ag", "Gd"],
        [
            ("a", "Periodic table notes", "Gold has atomic number 79 and the chemical symbol Au, from the Latin aurum."),
            ("b", "Precious metals", "Gold is dense, soft and resistant to corrosion, which made it useful for coinage."),
            ("c", "Mining history", "Large gold rushes took place in California and Victoria in the nineteenth century."),
        ],
        well_known=True,
    ),
    _item(
        "novel", "Who wrote the novel Pride and Prejudice?", "Jane Austen", ["Charlotte Bronte", "George Eliot"],
        [
            ("a", "English novels", "Pride and Prejudice was published in 1813 and was written by Jane Austen."),
            ("b", "Regency England", "The Regency period in England ran from 1811 to 1820."),
            ("c", "Reading list", "The course covers novels of manners from the early nineteenth century."),
        ],
        well_known=True, aliases=["Austen"],
    ),
    _item(
        "planet", "Which planet is known as the Red Planet?", "Mars", ["Venus", "Jupiter"],
        [
            ("a", "Solar system guide", "Iron oxide on its surface gives Mars a reddish colour, hence the name Red Planet."),
            ("b", "Observation tips", "Planets do not twinkle the way stars do when seen with the naked eye."),
            ("c", "Rover missions", "Several rovers have studied the surface of Mars, the so-called Red Planet."),
        ],
        well_known=True,
    ),
    _item(
        "wall", "In which year did the Berlin Wall fall?", "1989", ["1991", "1987"],
        [
            ("a", "Cold War timeline", "The Berlin Wall fell in November 1989, and Germany was reunified the following year."),
            ("b", "Berlin today", "Sections of the wall still stand as a memorial along the river Spree."),
            ("c", "Divided city", "For decades the wall separated the eastern and western parts of Berlin."),
        ],
        well_known=True,
    ),
    _item(
        "water", "At what temperature in degrees Celsius does water boil at sea level?", "100", ["90", "110"],
        [
            ("a", "Physics primer", "At sea-level pressure, pure water boils at 100 degrees Celsius."),
            ("b", "Cooking at altitude", "Water boils at a lower temperature in the mountains, so food takes longer to cook."),
            ("c", "States of matter", "Boiling is the change from liquid to gas throughout the body of a liquid."),
        ],
        well_known=True,
    ),
    _item(
        "library", "What time does the Halvorsen Institute library close on weekdays?", "19:30", ["21:00", "17:00"],
        [
            ("a", "Halvorsen Institute: visitor guide", "The library is open on weekdays from 08:00 and closes at 19:30."),
            ("b", "Halvorsen Institute: history", "The institute was founded to support research in coastal engineering."),
            ("c", "Halvorsen Institute: library rules", "Weekday closing time is 19:30. Bags must be left in the lockers."),
        ],
    ),
    _item(
        "board", "Who chairs the Tarn Valley Water Board?", "Mirela Voss", ["Anders Pell", "Joan Okafor"],
        [
            ("a", "Tarn Valley Water Board: annual report", "The board is chaired by Mirela Voss, who took up the post last spring."),
            ("b", "Tarn Valley Water Board: tariffs", "Household tariffs rose by two percent this year."),
            ("c", "Tarn Valley: reservoirs", "The valley is served by three reservoirs, the largest of which is at Ullmoor."),
        ],
        aliases=["Voss"],
    ),
    _item(
        "drone", "What is the maximum payload of the Kestrel K4 drone?", "2.4 kg", ["3.1 kg", "1.8 kg"],
        [
            ("a", "Kestrel K4: specification sheet", "Maximum payload: 2.4 kg. Flight time with full payload: 22 minutes."),
            ("b", "Kestrel K4: maintenance", "Propellers should be inspected after every ten hours of flight."),
            ("c", "Kestrel range overview", "The K4 is the mid-sized model in the Kestrel range."),
        ],
        aliases=["2.4 kilograms", "2.4kg"],
    ),
    _item(
        "conference", "In which city does Orrin Labs hold its annual developer conference?", "Tallinn", ["Riga", "Gdansk"],
        [
            ("a", "Orrin Labs: events", "The annual developer conference takes place in Tallinn every September."),
            ("b", "Orrin Labs: company profile", "Orrin Labs builds scheduling software for freight operators."),
            ("c", "Orrin Labs: travel note", "Delegates to the developer conference should book hotels in Tallinn early."),
        ],
    ),
    _item(
        "refund", "How many days is the refund window for Brightline Travel bookings?", "14", ["30", "7"],
        [
            ("a", "Brightline Travel: terms", "Bookings can be refunded in full within 14 days of purchase."),
            ("b", "Brightline Travel: contact", "Customer support is available by phone every day of the week."),
            ("c", "Brightline Travel: loyalty scheme", "Members earn points on every completed journey."),
        ],
        aliases=["14 days", "fourteen"],
    ),
    _item(
        "button", "What colour is the emergency stop button on the Veda 300 press?", "yellow", ["red", "blue"],
        [
            ("a", "Veda 300: operator manual", "The emergency stop button on the Veda 300 is yellow and sits on the left pillar."),
            ("b", "Veda 300: installation", "The press must be bolted to a level concrete floor before use."),
            ("c", "Veda product family", "The Veda 300 is a hydraulic press rated at three hundred tonnes."),
        ],
    ),
]


def load_items(path: str) -> List[Item]:
    """Read questions from a JSON Lines file, one object per line.

    Each line needs ``question`` and ``docs``. A document is a string or an
    object with ``text`` and optional ``id`` and ``title``. Optional fields:
    ``id``, ``answer``, ``aliases``, ``alternatives``.
    """
    items: List[Item] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(Item.from_dict(json.loads(line)))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
    if not items:
        raise ValueError(f"{path} holds no questions")
    return items


def save_items(items: List[Item], path: str) -> None:
    """Write questions as JSON Lines, in the format ``load_items`` reads."""
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
