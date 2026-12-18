"""Step 3: how well does speech-to-text handle mixed Urdu and English?

Reads a manifest (one JSON per line: {"audio": "path.wav", "text": "reference"})
and reports, for each setup:
  - WER: word error rate (lower is better). The standard ASR metric.
  - CER: character error rate. Fairer for Urdu, where spelling varies a lot.
  - Wrong-language rate: how often Whisper's own first guess was not Urdu/English
    (mostly "hi" = Hindi). This is the problem our language restriction fixes.

    python eval/asr_benchmark.py data/clips/manifest.jsonl
    python eval/asr_benchmark.py data/urduspeech/test.jsonl --limit 300 --whisper models/whisper-cs-lora-ct2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Different keyboards type the same Urdu letter with different Unicode characters.
_URDU_FIX = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۀ": "ۂ", "ۃ": "ہ", "أ": "ا", "إ": "ا", "آ": "آ"})
_DIACRITICS = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED]")   # zer, zabar, pesh... rarely written
_PUNCT = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_URDU_FIX)
    text = _DIACRITICS.sub("", text)
    text = _PUNCT.sub(" ", text.lower().replace("\u200c", ""))
    return " ".join(text.split())


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rates(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    w_err = w_tot = c_err = c_tot = 0
    for r, h in zip(refs, hyps):
        r, h = normalize(r), normalize(h)
        w_err += edit_distance(r.split(), h.split())
        w_tot += max(1, len(r.split()))
        c_err += edit_distance(list(r.replace(" ", "")), list(h.replace(" ", "")))
        c_tot += max(1, len(r.replace(" ", "")))
    return w_err / w_tot, c_err / c_tot


def run(manifest: Path, limit: int | None, whisper: str | None, restrict: bool, partial: Path | None = None):
    import soundfile as sf
    from agent import config
    from agent.stt import SpeechToText

    rows = [json.loads(line) for line in manifest.read_text("utf-8").splitlines() if line.strip()][:limit]
    stt = SpeechToText(model_name=whisper or config.WHISPER_MODEL)
    if partial:
        partial.write_text("", "utf-8")
    refs, hyps, wrong_lang, t0 = [], [], 0, time.perf_counter()
    for i, row in enumerate(rows, 1):
        path = Path(row["audio"]) if Path(row["audio"]).is_absolute() else manifest.parent / row["audio"]
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import numpy as np
            audio = np.interp(np.linspace(0, len(audio), int(len(audio) * 16000 / sr)), np.arange(len(audio)), audio).astype("float32")
        if restrict:
            t = stt.transcribe(audio)
            text, detected = t.text, t.detected
        else:  # plain Whisper: whatever language it guesses
            segs, info = stt.model.transcribe(audio, beam_size=1)
            text, detected = " ".join(s.text for s in segs), info.language
        wrong_lang += detected not in config.ALLOWED_LANGUAGES
        refs.append(row["text"])
        hyps.append(text)
        row["hyp"], row["detected"] = text, detected
        if partial:   # save every clip right away, so a crash doesn't lose the whole run
            with partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if i % 25 == 0:
            print(f"  {i}/{len(rows)} clips, {time.perf_counter() - t0:.0f}s", flush=True)
    wer, cer = error_rates(refs, hyps)
    return {"setup": f"{whisper or config.WHISPER_MODEL} | {'ur/en only' if restrict else 'auto language'}",
            "n": len(rows), "wer": round(wer, 4), "cer": round(cer, 4),
            "wrong_language_first_guess": round(wrong_lang / max(1, len(rows)), 4),
            "seconds": round(time.perf_counter() - t0, 1), "examples": rows[:15]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--whisper", help="model name or path to a CTranslate2 model folder")
    ap.add_argument("--only-restricted", action="store_true", help="skip the plain-Whisper baseline")
    args = ap.parse_args()

    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    name = f"asr_{args.manifest.parent.name}_{Path(args.whisper or 'base').name}.json"
    results = []
    for restrict in ([True] if args.only_restricted else [False, True]):
        partial = (out / name).with_suffix(f".{'restricted' if restrict else 'auto'}.jsonl")
        results.append(run(args.manifest, args.limit, args.whisper, restrict, partial))
    (out / name).write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    for r in results:
        print(f"{r['setup']:55} n={r['n']}  WER {r['wer']:.1%}  CER {r['cer']:.1%}  "
              f"wrong-language {r['wrong_language_first_guess']:.0%}  ({r['seconds']}s)")
