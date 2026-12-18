"""The loop that ties the five parts together:

    listen -> transcribe -> decide tool -> run tool -> reply -> speak -> listen ...

Run:
    python -m agent.main             # talk to it
    python -m agent.main --text      # type instead of speaking (good for debugging)
    python -m agent.main --no-voice  # print replies instead of speaking them
"""
from __future__ import annotations

import argparse
import threading
import time

from .tools import Notes, Reminders, Toolbox


class Timer:
    """Measures how long each stage takes. Step 2 is all about shrinking these numbers."""

    def __init__(self):
        self.marks: list[tuple[str, float]] = []
        self.t0 = time.perf_counter()

    def mark(self, name: str):
        self.marks.append((name, time.perf_counter()))

    def report(self) -> str:
        prev, parts = self.t0, []
        for name, t in self.marks:
            parts.append(f"{name} {1000 * (t - prev):.0f}ms")
            prev = t
        return " | ".join(parts) + f" | total {1000 * (prev - self.t0):.0f}ms"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true", help="type instead of using the mic")
    ap.add_argument("--no-voice", action="store_true", help="print replies, don't speak")
    args = ap.parse_args()

    print("Loading models (first run downloads them)...")
    from .llm import Brain
    brain = Brain()

    speaker = None
    if not args.no_voice:
        from .tts import Speaker
        speaker = Speaker()

    listener = stt = None
    if not args.text:
        from .audio import Listener
        from .stt import SpeechToText
        stt = SpeechToText()
        listener = Listener()

    speak_lock = threading.Lock()   # the main loop and reminders must not talk over each other

    def say(text: str):
        print(f"Agent: {text}")
        if speaker is None:
            return
        with speak_lock:
            if listener:
                listener.muted.set()      # mic off: don't let the agent hear itself
            try:
                speaker.say(text)
            finally:
                if listener:
                    time.sleep(0.2)       # let the room echo die down
                    listener.flush()
                    listener.muted.clear()

    def on_reminder(text: str):
        say(f"Reminder: {text}")

    reminders = Reminders(on_fire=on_reminder)
    reminders.start()
    tools = Toolbox(Notes(), reminders)

    print("Ready. Speak (or type) in Urdu or English. Ctrl+C to quit.\n")
    while True:
        try:
            if args.text:
                user_text = input("You: ").strip()
                if not user_text:
                    continue
                timer = Timer()
            else:
                audio = listener.next_utterance()
                timer = Timer()
                result = stt.transcribe(audio)
                timer.mark("stt")
                user_text = result.text
                if not user_text:
                    continue
                note = f" (Whisper first guessed '{result.detected}')" if result.detected != result.language else ""
                print(f"You [{result.language}]{note}: {user_text}")

            call = brain.decide(user_text)
            timer.mark("decide")
            tool_result = tools.run(call)
            if tool_result is not None:
                print(f"  tool: {call['tool']} -> {tool_result}")
            reply = brain.reply(user_text, tool_result)
            timer.mark("reply")
            say(reply)
            timer.mark("speak")
            print(f"  [{timer.report()}]\n")
        except KeyboardInterrupt:
            print("\nBye!")
            break


if __name__ == "__main__":
    main()
