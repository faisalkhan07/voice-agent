"""Compare the two Urdu voices on the same sentences: A = MMS first, then B = Matcha (the default).

    python scripts/compare_voices.py            # save wavs to data/voice_compare/ (silent)
    python scripts/compare_voices.py --play     # also play them, with a label before each
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import config  # noqa: E402
from agent.tts import Speaker, play  # noqa: E402

SENTENCES = [
    "میرا نام علی ہے اور میں لاہور میں رہتا ہوں۔",
    "آج موسم بہت اچھا ہے، چلو باہر چلتے ہیں۔",
    "مجھے کل صبح جلدی اٹھنا ہے۔",
    "آپ کا SOP note save ہو گیا۔",
    "ٹھیک ہے، 20 منٹ بعد یاد دلاؤں گا: assignment submit کرنی ہے۔",
    "میں نے GitHub پر نیا project upload کر دیا ہے۔",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", action="store_true", help="play the sentences out loud")
    args = ap.parse_args()

    import soundfile as sf
    out = config.DATA_DIR / "voice_compare"
    out.mkdir(parents=True, exist_ok=True)
    speakers = {name: Speaker(urdu=name) for name in ("mms", "matcha")}
    for speaker in speakers.values():
        speaker.render("ٹیسٹ test")   # warm-up, so the first timing is fair
    for i, sentence in enumerate(SENTENCES, 1):
        print(f"\n{i}. {sentence}")
        for name, speaker in speakers.items():
            t = time.perf_counter()
            audio, sr = speaker.render(sentence)
            took = time.perf_counter() - t
            sf.write(out / f"{i}_{name}.wav", audio, sr)
            print(f"   {'A' if name == 'mms' else 'B'} = {name:6} {took:.2f}s to make {audio.size / sr:.2f}s of speech", flush=True)
            if args.play:
                play(audio, sr)
                time.sleep(0.6)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
