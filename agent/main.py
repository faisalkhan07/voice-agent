"""The loop that ties everything together:

    listen -> transcribe -> decide tool -> run tool -> reply (streamed) -> speak -> listen ...

Step 2 speed-up, "pipelining": the reply is produced sentence by sentence. A worker
thread writes the next sentence and turns it into audio WHILE the current one is
playing, so you hear the first sentence long before the whole reply is finished.

Run:
    python -m agent.main                 # talk to it
    python -m agent.main --barge-in      # you can interrupt it (use headphones)
    python -m agent.main --text          # type instead of speaking (debugging)
    python -m agent.main --no-voice      # print replies instead of speaking
    python -m agent.main --llm models\\some-other-model.gguf
"""
from __future__ import annotations

import argparse
import queue
import threading
import time

import json

from . import config
from .replies import detect_lang, templated_reply
from .tools import Notes, Reminders, Toolbox


class Timer:
    """Measures each stage. 'first audio' is the number that decides if it feels live."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.marks: dict[str, float] = {}

    def mark(self, name: str):
        self.marks.setdefault(name, time.perf_counter())

    def report(self) -> str:
        return " | ".join(f"{k} {1000 * (v - self.t0):.0f}ms" for k, v in self.marks.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true", help="type instead of using the mic")
    ap.add_argument("--no-voice", action="store_true", help="print replies, don't speak")
    ap.add_argument("--barge-in", action="store_true", help="let me interrupt the agent (use headphones)")
    ap.add_argument("--llm", help="path to a different GGUF model")
    args = ap.parse_args()

    print("Loading models (first run downloads them)...")
    from .llm import Brain
    brain = Brain(args.llm)

    speaker = None
    if not args.no_voice:
        from .tts import Speaker
        speaker = Speaker()

    listener = stt = None
    if not args.text:
        from .audio import Listener
        from .stt import SpeechToText
        stt = SpeechToText()
        listener = Listener(barge_in=args.barge_in)

    speak_lock = threading.Lock()   # the main loop and reminders must not talk over each other

    def speak_sentences(sentences, timer: Timer | None = None) -> bool:
        """Speak an iterator of sentences with pipelining. Returns False if interrupted."""
        if speaker is None:
            for s in sentences:
                print(f"Agent: {s}")
                if timer:
                    timer.mark("first sentence")
            return True

        from .tts import play
        audio_q: queue.Queue = queue.Queue(maxsize=3)

        def produce():  # LLM + TTS on a worker thread
            try:
                for s in sentences:
                    if stop.is_set():
                        break   # you interrupted: stop generating, the LLM must be free for your next turn
                    print(f"Agent: {s}")
                    audio_q.put(speaker.render(s))
            finally:
                audio_q.put(None)

        with speak_lock:
            stop = listener.interrupted if listener else threading.Event()
            stop.clear()
            if listener:
                listener.speaking.set()
            threading.Thread(target=produce, daemon=True).start()
            finished = True
            try:
                while (item := audio_q.get()) is not None:
                    if timer:
                        timer.mark("first audio")
                    if not play(*item, stop=stop):
                        finished = False
                        print("  (interrupted)")
                        while audio_q.get() is not None:   # wait for the worker to stop
                            pass
                        break
            finally:
                if listener:
                    if finished:
                        time.sleep(0.2)       # let the room echo die down
                        listener.flush()      # drop anything the mic picked up from the speakers
                    listener.speaking.clear()
        return finished

    reminders = Reminders(on_fire=lambda text: speak_sentences([f"Reminder: {text}"]))
    reminders.start()
    tools = Toolbox(Notes(), reminders)
    # Load the file-search model in the background now, so the first question about your
    # CV doesn't wait ~6 s for it.
    threading.Thread(target=lambda: tools.docs(), daemon=True).start()

    # Every turn is also written to a log file as plain data. The terminal can show Urdu
    # in the wrong order, but the file always holds exactly what Whisper wrote.
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.DATA_DIR / "session_log.jsonl"

    print("Ready. Speak (or type) in Urdu or English. Ctrl+C to quit.\n")
    while True:
        try:
            if args.text:
                user_text = input("You: ").strip()
                if not user_text:
                    continue
                timer = Timer()
                lang, detected = detect_lang(user_text), "-"
            else:
                audio = listener.next_utterance()
                timer = Timer()
                result = stt.transcribe(audio)
                timer.mark("stt")
                # Reply in the language of the words we heard. The fine-tuned Whisper labels every
                # clip "ur", even English ones, so its label can't decide the reply language.
                user_text, lang, detected = result.text, detect_lang(result.text), result.detected
                if not user_text:
                    continue
                note = f" (Whisper first guessed '{result.detected}')" if result.detected != result.language else ""
                print(f"You [{lang}]{note}: {user_text}")

            call = brain.decide(user_text)
            timer.mark("decide")
            tool_result = tools.run(call, user_text)
            if tool_result is not None:
                print(f"  tool: {call['tool']}({call.get('text', '')!r}) -> {tool_result[:200]}")
                timer.mark("tool")
            fixed = templated_reply(call, tool_result, lang)
            sentences = [fixed] if fixed else brain.reply_stream(user_text, tool_result, lang)
            speak_sentences(sentences, timer)
            timer.mark("done")
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"heard": user_text, "lang": lang, "whisper_first_guess": detected,
                                    "call": call, "tool_result": tool_result, "templated": bool(fixed),
                                    "timings_ms": {k: round(1000 * (x - timer.t0)) for k, x in timer.marks.items()}},
                                   ensure_ascii=False) + "\n")
            print(f"  [{timer.report()}]\n")
        except (KeyboardInterrupt, EOFError):   # EOFError: piped input ran out
            print("\nBye!")
            break


if __name__ == "__main__":
    main()
