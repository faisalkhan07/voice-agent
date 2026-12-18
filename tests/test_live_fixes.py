"""Tests for problems found in the first live test with a real voice."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.duration import parse_duration_minutes  # noqa: E402
from agent.replies import detect_lang, templated_reply  # noqa: E402
from agent.tools import Notes, Reminders, Toolbox  # noqa: E402


def test_duration_words_and_digits():
    assert parse_duration_minutes("Remind me in two minutes to drink water") == 2        # LLM said 120
    assert parse_duration_minutes("remind me in 45 minutes") == 45
    assert parse_duration_minutes("remind me in an hour") == 60
    assert parse_duration_minutes("remind me in 2 hours") == 120
    assert parse_duration_minutes("مجھے بیس منٹ بعد یاد دلانا") == 20
    assert parse_duration_minutes("دو گھنٹے بعد یاد کروانا") == 120
    assert parse_duration_minutes("aadhe ghante baad yaad dilana") == 30
    assert parse_duration_minutes("remind me to call Ali") is None


def test_reminder_uses_spoken_duration_not_llm_number(tmp_path):
    tools = Toolbox(Notes(tmp_path / "n.json"), Reminders(lambda t: None, tmp_path / "r.json"))
    call = {"tool": "set_reminder", "text": "drink water", "number": 120}   # what the 3B model returned
    result = tools.run(call, "Remind me in two minutes to drink water")
    assert "2 minutes" in result and call["number"] == 2


def test_detect_lang():
    assert detect_lang("آج کیا کرنا ہے") == "ur"
    assert detect_lang("what is on my list") == "en"
    assert detect_lang("note کر لو SOP") == "ur"


def test_templates_follow_the_users_language():
    call = {"tool": "add_note", "text": "کل SOP ختم کرنی ہے", "number": 0}
    assert templated_reply(call, "Saved note #1: x", "ur").startswith("نوٹ محفوظ")
    assert templated_reply({"tool": "add_note", "text": "email Ali"}, "Saved note #1: email Ali", "en") == "Saved the note: email Ali"


def test_template_list_notes_and_errors():
    res = "Notes:\n1. finish SOP\n2. call Ali"
    assert templated_reply({"tool": "list_notes"}, res, "en") == "Your notes: finish SOP. call Ali"
    assert "finish SOP" in templated_reply({"tool": "list_notes"}, res, "ur")
    assert templated_reply({"tool": "list_notes"}, "There are no notes.", "ur") == "آپ کا کوئی نوٹ نہیں ہے۔"
    assert templated_reply({"tool": "remove_note"}, "Error: there is no note #5.", "ur") == "معذرت، یہ نہیں ہو سکا۔"


def test_template_reminder_and_llm_fallback():
    call = {"tool": "set_reminder", "text": "چائے بنانی ہے", "number": 20}
    assert templated_reply(call, "Reminder set...", "ur") == "ٹھیک ہے، 20 منٹ بعد یاد دلاؤں گا: چائے بنانی ہے"
    assert templated_reply({"tool": "none"}, None, "en") is None            # chit-chat -> LLM
    assert templated_reply({"tool": "search_files"}, "From your files: ...", "en") is None  # needs real language


def test_drop_thinking():
    from agent.llm import drop_thinking
    def run(tokens):
        return "".join(drop_thinking(tokens))
    assert run(["<think>", "\n\n", "</think>", "\n\n", "Hello", " there"]) == "Hello there"   # streamed
    assert run(["<think>\n\n</think>\n\nHello"]) == "Hello"                                  # all at once
    assert run(["Hel", "lo"]) == "Hello"                                                      # no thinking
    assert run(["<", "3 you"]) == "<3 you"
    assert run(["<think>", "never finished"]) == ""


def test_splitter_drops_lone_punctuation():
    from agent.llm import SentenceSplitter
    sp = SentenceSplitter()
    assert [*sp.feed('It is called "Voice Agent."'), *sp.flush()] == ['It is called "Voice Agent.']
