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


def test_istft_same_rebuilds_the_signal():
    import numpy as np
    from agent.tts import istft_same
    n_fft, hop = 1024, 256
    signal = np.sin(np.arange(hop * 40) * 0.05)
    pad = (n_fft - hop) // 2
    padded = np.pad(signal, pad)
    window = np.hanning(n_fft + 1)[:-1]
    frames = np.stack([padded[i * hop:i * hop + n_fft] * window for i in range(40)])
    out = istft_same(np.fft.rfft(frames, axis=1).T, n_fft, hop)
    assert out.size == signal.size
    assert np.allclose(out, signal, atol=1e-4)


def test_resample_length():
    import numpy as np
    from agent.tts import resample
    assert resample(np.zeros(16000, np.float32), 16000, 22050).size == 22050


def test_caption_is_not_a_request():
    from agent.stt import is_caption
    assert is_caption("موسیقی") and is_caption("[Music]") and is_caption("موسیقی۔")
    assert not is_caption("موسیقی لگاؤ") and not is_caption("play music")


def test_same_word_in_two_scripts():
    from eval.asr_benchmark import lenient_wer, same_spoken_word
    for latin, urdu in [("shooting", "شوٹنگ"), ("photo", "فوٹو"), ("project", "پروجیکٹ")]:
        assert same_spoken_word(latin, urdu), latin
    assert not same_spoken_word("photo", "شوٹنگ") and not same_spoken_word("photo", "video")
    assert lenient_wer(["میں shooting کے بعد"], ["میں شوٹنگ کے بعد"]) == 0


def test_empty_note_asks_then_saves_the_answer(tmp_path):
    tools = Toolbox(Notes(tmp_path / "n.json"), Reminders(lambda t: None, tmp_path / "r.json"))
    call = {"tool": "add_note", "text": "Note written", "number": 0}
    result = tools.run(call, "Can you write a note?")
    assert result.startswith("Ask") and templated_reply(call, result, "en") == "Sure, what should the note say?"
    assert tools.notes.list() == "There are no notes."
    answer = {"tool": "none", "text": "", "number": 0}
    assert "buy milk" in tools.run(answer, "buy milk") and answer["tool"] == "add_note"
    assert tools.run({"tool": "none"}, "hello") is None            # back to normal afterwards


def test_command_after_empty_note_still_works(tmp_path):
    tools = Toolbox(Notes(tmp_path / "n.json"), Reminders(lambda t: None, tmp_path / "r.json"))
    tools.run({"tool": "add_note", "text": ""}, "نوٹ لکھو")
    assert "no reminders" in tools.run({"tool": "list_reminders"}, "which reminders do I have?")
    assert tools.notes.list() == "There are no notes."


def test_is_empty_note():
    from agent.guards import is_empty_note
    assert is_empty_note("No, write a note for me.") and is_empty_note("ایک نوٹ لکھو")
    assert not is_empty_note("write a note: buy milk") and not is_empty_note("یاد رکھنا کہ کل SOP ختم کرنی ہے")


def test_word_checks():
    from agent.guards import check_call
    def tool(chosen, text):
        return check_call({"tool": chosen, "text": "x", "number": 0}, text)["tool"]
    assert tool("web_search", "کیا aliens سچ میں exist کرتے ہیں؟") == "none"
    assert tool("web_search", "گوگل پہ سرچ کرو") == "web_search"
    assert tool("list_notes", "مطلب کیا ہے؟") == "none"
    assert tool("list_notes", "aaj kya karna hai?") == "list_notes"
    assert tool("none", "Can you use my browser WhatsApp to send a message to Nadia Khan?") == "unsupported"
    assert tool("web_search", "واتس اپ پہ نادیا کو میسج کر سکتے ہو گوگل پہ") == "unsupported"
    assert tool("set_reminder", "remind me in an hour to call Ali") == "set_reminder"
    assert tool("web_search", "google how to send a message on WhatsApp") == "web_search"
    assert tool("none", "what is message passing in graph networks?") == "none"


def test_reminder_without_a_time():
    from agent.guards import check_call
    def tool(text):
        return check_call({"tool": "set_reminder", "text": "x", "number": 0}, text)["tool"]
    assert tool("لکھ لو کہ امی کی دوائی لانی ہے") == "add_note"
    assert tool("don't let me forget to email Professor Ahmed") == "add_note"
    assert tool("Ali ko call karo") == "unsupported"
    assert tool("buy milk on the way home") == "add_note"       # the LLM invented "30 minutes"
    assert tool("aadhe ghante baad yaad dila dena namaz ka") == "set_reminder"
    assert tool("set a 10 minute timer") == "set_reminder"
    assert tool("remind me to call Ali") == "set_reminder"


def test_whisper_encoder_runs_once_per_clip():
    import numpy as np
    from types import SimpleNamespace
    from agent.stt import reuse_encoder_output
    runs = []
    model = SimpleNamespace(encode=lambda f: runs.append(1) or len(runs))
    reuse_encoder_output(model)
    clip = np.random.rand(128, 3000).astype(np.float32)
    again = clip.copy()
    again[:, 360] = 0                       # faster-whisper drops one frame the second time
    assert model.encode(clip) == 1 and model.encode(again) == 1
    other = np.random.rand(128, 3000).astype(np.float32)
    assert model.encode(other) == 2         # a different clip is really encoded


def test_reply_language_comes_from_the_words():
    from agent.replies import detect_lang
    assert detect_lang("Open the calculator please.") == "en"
    assert detect_lang("LinkedIn کھولو اور messages check کرو") == "ur"
