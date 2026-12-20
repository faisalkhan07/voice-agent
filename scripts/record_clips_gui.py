"""Record your test sentences in a small window that shows Urdu correctly.

The Windows terminal can't draw Urdu properly (letters come out disconnected and
in the wrong order). A normal window can, so this does the same job as
record_clips.py but shows each sentence big and readable.

    python scripts/record_clips_gui.py

Keys:  Enter = start recording / keep the clip     R = redo     D = fix text direction     Esc = quit
It resumes where you stopped, and saves to data/clips/ (same files as record_clips.py).

    python scripts/record_clips_gui.py --redo 12,15,31   # throw away those clips and record them again

Text direction: Urdu is read from right to left. Some windows put the pieces of a mixed
sentence ("کل میری meeting ہے professor کے ساتھ") in the wrong order, and then you would
read the sentence differently from how it is written. We mark the sentence as right-to-left
with an invisible Unicode control character. If a sentence still looks wrong (the first
words should sit at the RIGHT edge), press D to switch the fix off or on.
"""
import argparse
import json
import sys
import threading
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import record_clips  # noqa: E402
from agent import config  # noqa: E402
from agent.audio import load_vad  # noqa: E402


RLE, PDF = "\u202b", "\u202c"      # "start right-to-left block" / "end block"


def clip_name(text: str) -> str:
    """Stable file name: the sentence's position in the list, so redoing a clip reuses its name."""
    return f"clip_{record_clips.SENTENCES.index(text) + 1:03d}.wav"


def redo(numbers: list[int]):
    """Move the chosen clips out of the way so the recorder asks for them again."""
    out_dir = config.DATA_DIR / "clips"
    manifest = out_dir / "manifest.jsonl"
    names = {f"clip_{n:03d}.wav" for n in numbers}
    lines = manifest.read_text("utf-8").splitlines()
    keep = [line for line in lines if json.loads(line)["audio"] not in names]
    manifest.write_text("\n".join(keep) + "\n", "utf-8")
    old = out_dir / "replaced"
    old.mkdir(exist_ok=True)
    for name in names:
        if (out_dir / name).exists():
            (out_dir / name).replace(old / name)
    print(f"Moved {len(lines) - len(keep)} clips to {old}; they will be asked for again.")


class App:
    def __init__(self, root: tk.Tk):
        import sounddevice as sd
        import soundfile as sf

        self.sd, self.sf = sd, sf
        self.root = root
        self.out_dir = config.DATA_DIR / "clips"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = self.out_dir / "manifest.jsonl"
        done = ({json.loads(line)["text"] for line in self.manifest.read_text("utf-8").splitlines() if line.strip()}
                if self.manifest.exists() else set())
        self.todo = [s for s in record_clips.SENTENCES if s not in done]
        self.total = len(record_clips.SENTENCES)
        self.index = len(done)           # clips already saved
        self.audio = None
        self.state = "ready"             # ready -> recording -> review
        self.rtl_fix = True
        self.vad = load_vad()

        root.title("Record test sentences")
        root.geometry("1000x450")
        self.counter = tk.Label(root, font=("Segoe UI", 14))
        self.counter.pack(pady=(20, 0))
        self.sentence = tk.Label(root, font=("Segoe UI", 34), wraplength=920, justify="center")
        self.sentence.pack(expand=True, fill="both", padx=30)
        self.status = tk.Label(root, font=("Segoe UI", 16), fg="#444")
        self.status.pack(pady=(0, 25))
        root.bind("<Return>", lambda e: self.on_enter())
        root.bind("<r>", lambda e: self.on_redo())
        root.bind("<R>", lambda e: self.on_redo())
        root.bind("<d>", lambda e: self.toggle_dir())
        root.bind("<D>", lambda e: self.toggle_dir())
        root.bind("<Escape>", lambda e: root.destroy())
        self.show()

    def show(self):
        if not self.todo:
            self.counter.config(text=f"{self.total}/{self.total}")
            self.sentence.config(text="All done! Close this window.")
            self.status.config(text="Next: python eval/asr_benchmark.py data/clips/manifest.jsonl")
            self.state = "finished"
            return
        self.counter.config(text=f"{self.index + 1} / {self.total}")
        self.sentence.config(text=self.shown(self.todo[0]), fg="black")
        self.status.config(text="Press Enter, then read the sentence naturally.  (Order looks wrong? Press D)")
        self.state = "ready"

    def shown(self, text: str) -> str:
        has_urdu = any("\u0600" <= ch <= "\u06ff" for ch in text)
        return RLE + text + PDF if (self.rtl_fix and has_urdu) else text

    def toggle_dir(self):
        self.rtl_fix = not self.rtl_fix
        if self.todo:
            self.sentence.config(text=self.shown(self.todo[0]))

    def on_enter(self):
        if self.state == "ready":
            self.state = "recording"
            self.sentence.config(fg="#b00020")
            self.status.config(text="Recording... (stops by itself when you go quiet)")
            threading.Thread(target=self.record, daemon=True).start()
        elif self.state == "review":
            self.save()

    def on_redo(self):
        if self.state == "review":
            self.show()

    def record(self):
        self.audio = record_clips.record_one(self.sd, self.vad)
        self.root.after(0, self.after_record)

    def after_record(self):
        secs = len(self.audio) / config.SAMPLE_RATE
        self.state = "review"
        self.sentence.config(fg="#1b5e20")
        self.status.config(text=f"Got {secs:.1f}s, playing it back.   Enter = keep    R = redo")
        self.sd.play(self.audio, config.SAMPLE_RATE)

    def save(self):
        self.sd.stop()
        text = self.todo.pop(0)
        self.index += 1
        name = clip_name(text)
        self.sf.write(self.out_dir / name, self.audio, config.SAMPLE_RATE)
        with self.manifest.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"audio": name, "text": text}, ensure_ascii=False) + "\n")
        self.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", help="comma-separated clip numbers to record again, e.g. 12,15,31")
    args = ap.parse_args()
    if args.redo:
        redo([int(x) for x in args.redo.split(",")])
    root = tk.Tk()
    App(root)
    root.mainloop()
