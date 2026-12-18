"""Fixed replies for tool actions, in Urdu and English.

Why not let the LLM word every reply? In the first live test a 3B model:
  - answered in English to an Urdu request,
  - invented details from earlier turns ("drink water" for a SOP note),
  - wrote Urdu that didn't make sense.
For actions where we already KNOW what happened (note saved, app opened), a template is
faster, always correct and always in the user's language. The LLM only writes the reply
when real language is needed: chit-chat, general questions, answers from your files.
"""
from __future__ import annotations

import re

_URDU = re.compile("[\u0600-\u06FF]")


def detect_lang(text: str) -> str:
    """'ur' if the text has Urdu script in it, else 'en'."""
    return "ur" if _URDU.search(text) else "en"


def fmt_minutes(m: float) -> str:
    return f"{m:g}"


def templated_reply(call: dict, result: str | None, lang: str) -> str | None:
    """Return a ready-made reply, or None if the LLM should write it."""
    tool = call.get("tool", "none")
    text = str(call.get("text", "")).strip()
    ur = lang == "ur"
    if result is None or tool == "none" or tool == "search_files":
        return None
    if tool == "unsupported":
        return ("معذرت، یہ میں نہیں کر سکتا۔ میں نوٹ لکھ سکتا ہوں، یاد دلا سکتا ہوں، اور ایپس کھول سکتا ہوں۔" if ur else
                "Sorry, I can't do that. I can take notes, set reminders, and open apps and websites.")
    if result.startswith("Ask:"):
        return "نوٹ میں کیا لکھوں؟" if ur else "Sure, what should the note say?"
    if result.startswith("Error"):
        return "معذرت، یہ نہیں ہو سکا۔" if ur else "Sorry, I couldn't do that. " + result.removeprefix("Error:").strip()

    if tool == "add_note":
        return f"نوٹ محفوظ کر لیا: {text}" if ur else f"Saved the note: {text}"
    if tool == "list_notes":
        if result.startswith("There are no"):
            return "آپ کا کوئی نوٹ نہیں ہے۔" if ur else "You have no notes."
        items = [line.split(". ", 1)[1] for line in result.splitlines()[1:] if ". " in line]
        return ("آپ کے نوٹس یہ ہیں: " + "۔ ".join(items)) if ur else "Your notes: " + ". ".join(items)
    if tool == "remove_note":
        return "نوٹ ہٹا دیا۔" if ur else "Removed the note."
    if tool == "set_reminder":
        m = fmt_minutes(float(call.get("number", 0) or 0))
        return f"ٹھیک ہے، {m} منٹ بعد یاد دلاؤں گا: {text}" if ur else f"OK, I'll remind you in {m} minutes: {text}"
    if tool == "list_reminders":
        if result.startswith("There are no"):
            return "کوئی ریمائنڈر نہیں لگا ہوا۔" if ur else "You have no reminders."
        items = [line[2:].split(": ", 1)[1] for line in result.splitlines()[1:] if ": " in line]
        return ("آپ کے ریمائنڈر یہ ہیں: " + "۔ ".join(items)) if ur else "Your reminders: " + ". ".join(items)
    if tool == "get_time":
        when = result.removeprefix("It is ")
        return f"ابھی وقت ہے {when}" if ur else result
    if tool in ("open_app", "open_project", "open_website"):
        name = result.removeprefix("Opened project ").removeprefix("Opened ").rstrip(".")
        return f"{name} کھول دیا۔" if ur else f"Opened {name}."
    if tool == "web_search":
        return f"گوگل پر تلاش کر دیا: {text}" if ur else f"Searched Google for {text}."
    if tool == "youtube":
        return f"یوٹیوب پر کھول دیا: {text}" if ur else f"Opened YouTube for {text}."
    if tool == "volume":
        return "آواز ٹھیک کر دی۔" if ur else result
    return None
