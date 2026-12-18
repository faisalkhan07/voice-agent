"""Step 3: record your own test clips (about 15 minutes for 40 sentences).

Shows one sentence at a time. Press Enter, read it naturally (the way you'd really
say it), and recording stops by itself when you go quiet. Saves to data/clips/.
These clips are a TEST set only: they measure the model on your voice and accent.

    python scripts/record_clips.py            # resumes where you stopped
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import config  # noqa: E402

SENTENCES = [
    "یاد رکھنا کہ کل SOP finish کرنی ہے",
    "مجھے بیس منٹ بعد remind کرنا کہ chai بنانی ہے",
    "آج کیا کیا کام باقی ہیں",
    "میرے CV میں کون سے projects ہیں",
    "Cursor کھولو اور hallucination project open کرو",
    "YouTube پہ lo-fi music لگاؤ",
    "volume تھوڑا کم کر دو",
    "Google کرو masters in AI Germany deadlines",
    "کل میری meeting ہے professor کے ساتھ تین بجے",
    "یار یہ model بہت slow چل رہا ہے",
    "LinkedIn کھولو اور messages check کرو",
    "میں نے آج gym میں leg day کیا",
    "Kaggle پہ training start ہو گئی ہے کیا",
    "اس paper کا summary بتاؤ",
    "mujhe ek email draft karni hai scholarship ke liye",
    "CS2 میں آج میں نے ace مارا",
    "پانی پینے کا reminder ایک گھنٹے بعد لگا دو",
    "GitHub پہ نیا repository بناؤ",
    "اس hallucination heatmap کا accuracy کتنا تھا",
    "Spotify پہ Atif Aslam کے songs چلاؤ",
    "remind me in ten minutes to call Ammi",
    "what does my SOP say about research experience",
    "open the calculator please",
    "how much time is left before the deadline",
    "set a timer for five minutes",
    "میرا IELTS کا result کب آئے گا",
    "notes میں لکھ لو کہ passport renew کروانا ہے",
    "آج weather کیسا ہے Lahore میں",
    "first note delete کر دو وہ ہو گیا",
    "Claude سے پوچھو کہ LoRA کیا ہوتا ہے",
    "laptop کی battery low ہے charger لگاؤ",
    "یہ code میں bug کہاں ہے",
    "Friday کو presentation ہے slides ready کرنی ہیں",
    "میں تھوڑی دیر میں واپس آتا ہوں",
    "screen recording start کرو demo کے لیے",
    "Whisper کا word error rate کتنا آیا",
    "کل صبح نو بجے کا alarm لگا دو",
    "اپنے GPU کا temperature check کرو",
    "اس ہفتے کا plan بتاؤ",
    "thank you یار بہت help ہوئی",
]


def record_one(sd, vad, max_s=12) -> np.ndarray:
    import torch
    from agent.audio import Segmenter

    seg = Segmenter(silence_ms=1000, max_s=max_s)
    with sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1, dtype="float32", blocksize=config.CHUNK) as mic:
        while True:
            chunk, _ = mic.read(config.CHUNK)
            chunk = chunk[:, 0].copy()
            prob = vad(torch.from_numpy(chunk), config.SAMPLE_RATE).item()
            out = seg.push(chunk, prob)
            if out is not None:
                vad.reset_states()
                return out


def main():
    import sounddevice as sd
    import soundfile as sf
    from silero_vad import load_silero_vad

    out_dir = config.DATA_DIR / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.jsonl"
    done = {json.loads(l)["text"] for l in manifest.read_text("utf-8").splitlines()} if manifest.exists() else set()
    vad = load_silero_vad()
    todo = [s for s in SENTENCES if s not in done]
    print(f"{len(done)} recorded, {len(todo)} to go. Ctrl+C to stop anytime.\n")
    for i, text in enumerate(todo, len(done) + 1):
        while True:
            input(f"[{i}/{len(SENTENCES)}]  {text}\n   Press Enter, then speak...")
            audio = record_one(sd, vad)
            print(f"   got {len(audio) / config.SAMPLE_RATE:.1f}s. Playing back...")
            sd.play(audio, config.SAMPLE_RATE)
            sd.wait()
            if input("   Keep it? [Enter = yes, r = redo] ").strip().lower() != "r":
                break
        name = f"clip_{i:03d}.wav"
        sf.write(out_dir / name, audio, config.SAMPLE_RATE)
        with manifest.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"audio": name, "text": text}, ensure_ascii=False) + "\n")
    print("All done! Run: python eval/asr_benchmark.py data/clips/manifest.jsonl")


if __name__ == "__main__":
    main()
