"""Fast tests: no models, no mic, no GPU. Run with: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.audio import Segmenter  # noqa: E402
from agent.llm import parse_decision  # noqa: E402
from agent.stt import pick_language  # noqa: E402
from agent.tools import Notes, Reminders, Toolbox  # noqa: E402
from agent.tts import split_by_script  # noqa: E402


# --- Listening ---
def test_segmenter_cuts_one_utterance():
    seg = Segmenter(silence_ms=96, preroll_ms=64)  # 3 silent chunks end it, keep 2 chunks of pre-roll
    chunk = np.ones(512, dtype=np.float32)
    probs = [0, 0, 0, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1]
    outs = [seg.push(chunk, p) for p in probs]
    assert all(o is None for o in outs[:-1])
    # 2 pre-roll chunks (incl. the first speech one) + 2 more speech + 3 silence
    assert outs[-1].size == 512 * 7


def test_segmenter_ignores_silence():
    seg = Segmenter()
    assert all(seg.push(np.zeros(512, np.float32), 0.0) is None for _ in range(200))


# --- Understanding ---
def test_hindi_guess_becomes_urdu():
    assert pick_language("hi", [("hi", 0.6), ("en", 0.3), ("ur", 0.05)]) == "ur"


def test_allowed_language_kept():
    assert pick_language("en", [("en", 0.9)]) == "en"


def test_unsure_english_on_mixed_speech_becomes_urdu():
    assert pick_language("en", [("en", 0.55), ("ur", 0.2), ("hi", 0.15)]) == "ur"


# --- Thinking ---
def test_parse_decision_guards():
    assert parse_decision("not json")["tool"] == "none"
    assert parse_decision('{"tool": "hack_pc", "text": "", "number": 0}')["tool"] == "none"
    assert parse_decision('{"tool": "add_note", "text": "x", "number": 0}')["tool"] == "add_note"


# --- Speaking ---
def test_split_mixed_text():
    assert split_by_script("آپ کا SOP note save ہو گیا") == [
        ("ur", "آپ کا"), ("en", "SOP note save"), ("ur", "ہو گیا")]


def test_split_pure_and_empty():
    assert split_by_script("Hello there, Faisal!") == [("en", "Hello there, Faisal!")]
    assert split_by_script("  ... 123 ") == []


# --- Tools ---
def test_notes_roundtrip(tmp_path):
    notes = Notes(tmp_path / "n.json")
    tools = Toolbox(notes, Reminders(lambda t: None, tmp_path / "r.json"))
    assert "Saved" in tools.run({"tool": "add_note", "text": "finish SOP", "number": 0})
    assert "finish SOP" in tools.run({"tool": "list_notes"})
    assert "Error" in tools.run({"tool": "remove_note", "number": 5})
    tools.run({"tool": "remove_note", "number": 1})
    assert Notes(tmp_path / "n.json").list() == "There are no notes."  # saved to disk
    assert tools.run({"tool": "none"}) is None


def test_reminder_fires_once(tmp_path):
    now = [1000.0]
    fired = []
    r = Reminders(fired.append, tmp_path / "r.json", clock=lambda: now[0])
    r.add("drink tea", 20)
    r.check()
    assert fired == []
    now[0] += 20 * 60
    r.check()
    r.check()
    assert fired == ["drink tea"]
