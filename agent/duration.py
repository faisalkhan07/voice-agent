"""Read "in two minutes" / "آدھے گھنٹے بعد" / "20 minute" straight from the words.

In the first live test the 3B model turned "two minutes" into 120 minutes. Numbers are
exactly what a small LLM gets wrong and a few lines of code get right, so for reminders
we parse the duration ourselves and only trust the LLM for WHAT to remind about.
"""
from __future__ import annotations

import re

NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50,
    "sixty": 60, "a": 1, "an": 1,
    "ایک": 1, "دو": 2, "تین": 3, "چار": 4, "پانچ": 5, "چھ": 6, "سات": 7, "آٹھ": 8, "نو": 9, "دس": 10,
    "پندرہ": 15, "بیس": 20, "تیس": 30, "چالیس": 40, "پچاس": 50, "ساٹھ": 60,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "panch": 5, "das": 10, "pandrah": 15,
    "bees": 20, "tees": 30, "chalis": 40, "pachas": 50,
}
UNIT = r"(minutes?|mins?|منٹ|منٹوں|minute|ghante|ghanta|hours?|hrs?|گھنٹے|گھنٹہ|گھنٹوں)"
HALF = re.compile(r"(half an? hour|aadha ghanta|aadhe ghante|آدھا گھنٹہ|آدھے گھنٹے|آدھ گھنٹہ|آدھ گھنٹے)", re.I)
PAT = re.compile(rf"(\d+(?:\.\d+)?|[^\W\d_]+(?:-[^\W\d_]+)?)\s*{UNIT}", re.I)


def parse_duration_minutes(text: str) -> float | None:
    """Minutes found in `text`, or None if there is no clear duration."""
    t = text.lower().replace("،", " ").replace("۔", " ")
    if HALF.search(t):
        return 30.0
    for m in PAT.finditer(t):
        raw, unit = m.group(1), m.group(2)
        if raw.replace(".", "", 1).isdigit():
            n = float(raw)
        elif raw in NUMBERS:
            n = float(NUMBERS[raw])
        else:
            continue
        is_hour = unit in ("hour", "hours", "hr", "hrs", "ghante", "ghanta", "گھنٹے", "گھنٹہ", "گھنٹوں")
        return n * 60 if is_hour else n
    return None
