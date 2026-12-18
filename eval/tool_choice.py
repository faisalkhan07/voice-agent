"""Does the LLM pick the right tool? Compare models on the same labeled sentences.

    python eval/tool_choice.py models\\qwen2.5-3b.gguf models\\Qwen3-4B-Instruct.gguf

Sentences mix English, Urdu script and Roman Urdu, plus phrasings that are NOT in
the prompt's examples, because that's where small models slip.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.guards import check_call  # noqa: E402
from agent.llm import Brain  # noqa: E402

# (sentence, expected tool, expected number or None)
CASES = [
    # notes
    ("don't let me forget to email Professor Ahmed", "add_note", None),
    ("note kar lo ke Monday ko IELTS ki fees jama karwani hai", "add_note", None),
    ("لکھ لو کہ امی کی دوائی لانی ہے", "add_note", None),
    ("what's on my to-do list?", "list_notes", None),
    ("mere notes parh ke sunao", "list_notes", None),
    ("میرے کام کیا کیا باقی ہیں؟", "list_notes", None),
    ("the third one is done, remove it", "remove_note", 3),
    ("pehla wala note delete kar do", "remove_note", 1),
    # reminders
    ("ping me in 45 minutes to check the Kaggle run", "set_reminder", 45),
    ("aadhe ghante baad yaad dila dena namaz ka", "set_reminder", 30),
    ("دو گھنٹے بعد مجھے یاد کروانا کہ کھانا کھانا ہے", "set_reminder", 120),
    ("set a 10 minute timer", "set_reminder", 10),
    ("which reminders do I have?", "list_reminders", None),
    # time
    ("time kya ho raha hai?", "get_time", None),
    ("آج کون سی تاریخ ہے؟", "get_time", None),
    # files
    ("what did I write about my final year project in my CV?", "search_files", None),
    ("meri SOP ka pehla paragraph kis baare mein hai?", "search_files", None),
    ("میرے CV میں کون سی skills لکھی ہیں؟", "search_files", None),
    # apps / projects
    ("fire up the calculator", "open_app", None),
    ("Spotify chala do", "open_app", None),
    ("کرسر کھول دو", "open_app", None),
    ("open the voice agent project", "open_project", None),
    ("heatmap wala project kholo", "open_project", None),
    # web
    ("take me to my GitHub", "open_website", None),
    ("Gmail kholo", "open_website", None),
    ("look up scholarship deadlines for DAAD", "web_search", None),
    ("گوگل پہ دیکھو کہ کل لاہور میں موسم کیسا ہوگا", "web_search", None),
    ("play some Atif Aslam songs", "youtube", None),
    ("یوٹیوب پہ CS2 highlights لگاؤ", "youtube", None),
    # volume
    ("it's too loud", "volume", None),
    ("awaz thori barha do", "volume", None),
    ("mute karo", "volume", None),
    # no tool
    ("explain what LoRA fine-tuning is in simple words", "none", None),
    ("tum kaise ho yaar?", "none", None),
    ("آپ کا نام کیا ہے؟", "none", None),
    ("tell me a joke about programmers", "none", None),
]

# Added after the second live test. The first five are real sentences the agent got wrong.
LIVE_CASES = [
    ("مطلب کیا ہے؟", "none", None),
    ("کیا aliens سچ میں exist کرتے ہیں؟", "none", None),
    ("آج کیا کرنا یہ بتاؤ", "list_notes", None),
    ("واتس اپ پہ نادیا کو میسج کر سکتے ہو گوگل پہ", "unsupported", None),
    ("Can you use my browser WhatsApp to send a message to Nadia Khan?", "unsupported", None),
    ("Can you write a note?", "add_note", None),   # the agent then asks what to write
    ("Ali ko call karo", "unsupported", None),
    ("send an email to my professor", "unsupported", None),
    ("who invented Python?", "none", None),
    ("چاند زمین سے کتنا دور ہے؟", "none", None),
    ("show me my tasks", "list_notes", None),
    ("google best laptops for students", "web_search", None),
]


def evaluate(model_path: str) -> dict:
    brain = Brain(model_path)
    rows, correct, number_ok, number_total, times = [], 0, 0, 0, []
    for text, tool, number in CASES + LIVE_CASES:
        t = time.perf_counter()
        raw = brain.decide_raw(text)
        call = check_call(raw, text)
        times.append(time.perf_counter() - t)
        ok = call["tool"] == tool
        correct += ok
        if number is not None:
            number_total += 1
            number_ok += ok and abs(float(call.get("number", 0)) - number) < 0.5
        rows.append({"text": text, "expected": tool, "got": call, "ok": ok, "raw_tool": raw["tool"]})
    del brain
    return {"model": Path(model_path).name, "accuracy": correct / len(rows),
            "first_36": sum(r["ok"] for r in rows[:len(CASES)]), "live_12": sum(r["ok"] for r in rows[len(CASES):]),
            "llm_alone": sum(r["raw_tool"] == r["expected"] for r in rows),
            "numbers_right": f"{number_ok}/{number_total}",
            "median_ms": round(1000 * sorted(times)[len(times) // 2]), "rows": rows}


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    results = [evaluate(p) for p in sys.argv[1:]]
    (out_dir / "tool_choice.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n{'model':45} accuracy  numbers  median")
    for r in results:
        print(f"{r['model']:45} {r['accuracy']:.0%}      {r['numbers_right']:7}  {r['median_ms']}ms")
        print(f"   original {r['first_36']}/{len(CASES)}, from live test {r['live_12']}/{len(LIVE_CASES)}, "
              f"LLM without the word checks {r['llm_alone']}/{len(r['rows'])}")
        for row in r["rows"]:
            if not row["ok"]:
                print(f"   MISS: {row['text']!r} expected {row['expected']}, got {row['got']['tool']}")
