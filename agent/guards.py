"""Simple checks on the LLM's tool choice, in plain code.

A 3B model sometimes grabs a tool it shouldn't: in the second live test "do aliens exist?"
opened Google, "what does it mean?" read out the notes, and "can you write a note?" saved a note
that said "Note written". Some tools only make sense when certain words were said, so we check.
"""
from __future__ import annotations

import re

_SEARCH = re.compile(r"google|گوگل|search|سرچ|look\s?up|\bweb\b|online|internet|انٹرنیٹ|تلاش|ڈھونڈ|dhoond|dhund|browse", re.I)
_NOTES = re.compile(r"\bnotes?\b|نوٹ|\blist\b|لسٹ|to-?\s?do\b|\btasks?\b|ٹاسک|\bkaa?m\b|کام|\bkarna\b|\bkarne\b|کرنا|کرنے|کرنی"
                    r"|have to do|need to do|should i do|pending|باقی|\bplans?\b|پلان|\byaad\b|یاد", re.I)
# A reminder needs a time. "لکھ لو" (write down) and "call Ali" without one are something else.
_REMINDER = re.compile(r"\d|remind|alarm|timer|\byaad\b|یاد|ریمائنڈ|الارم|\bbaad\b|بعد|minute|منٹ|hour|\bghant|گھنٹ"
                       r"|o'?clock|\bbaje\b|بجے|second|later", re.I)
_WRITE = re.compile(r"\bnote\b|نوٹ|write|لکھ|\blikh|forget|بھول|\bbhool", re.I)
_HOW_TO = re.compile(r"how (to|do|can i)|\bkaise\b|کیسے", re.I)
_CHANNEL = r"(whats\s?app|message|msg|sms|e-?mail|واٹس|واتس|میسج|میسیج|پیغام|ای\s?میل)"
_SEND = r"(send|bhej|بھیج)"
_CANT = re.compile(rf"{_SEND}.*{_CHANNEL}|{_CHANNEL}.*{_SEND}"
                   r"|(message|msg|میسج|میسیج|\bcall|کال|فون|e-?mail|ای\s?میل)\s*(kar|کر)"
                   r"|\bko (call|phone|message|text|email)\b|^((can|could|will) you |please )*(call|phone|text|message|email) (my |to )?\w+[.?! ]*$", re.I)

# Words that carry no content in "can you write a note for me please?"
_NOTE_FILLER = set("""no yes ok okay please can could will would you just write take make add save create put down me my a an
another new one the this that it note notes for to i want need have written saved something hey
نوٹ ایک نیا یہ وہ میرا میرے لیے لئے لکھو لکھ لکھنا لو دو کرو کر سکتے سکتی ہو ہیں کیا پلیز آپ تم مجھے ہے بناؤ محفوظ نہیں
ek likho likh lo do karo kar sakte ho kya aap tum mere liye bana banao nahi""".split())


def is_empty_note(text: str) -> bool:
    """True for "can you write a note?": a request for a note that doesn't say what to write."""
    words = re.findall(r"[^\W_]+", text.lower())
    return all(w in _NOTE_FILLER for w in words)


def check_call(call: dict, user_text: str) -> dict:
    """Return the call, corrected if the words the user said don't fit the chosen tool."""
    tool = call.get("tool", "none")
    if (tool in ("none", "web_search", "open_website", "open_app")
            or (tool == "set_reminder" and not _REMINDER.search(user_text) and not _WRITE.search(user_text))) and _CANT.search(user_text) \
            and not _HOW_TO.search(user_text):
        return {"tool": "unsupported", "text": call.get("text", ""), "number": 0}
    if tool == "set_reminder" and not _REMINDER.search(user_text):
        return {**call, "tool": "add_note", "number": 0}   # no time was said: the LLM would invent one
    if tool == "web_search" and not _SEARCH.search(user_text):
        return {"tool": "none", "text": "", "number": 0}
    if tool == "list_notes" and not _NOTES.search(user_text):
        return {"tool": "none", "text": "", "number": 0}
    return call
