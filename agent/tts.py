"""Part 4: SPEAK. Text to speech with Meta's MMS voices (one Urdu, one English).

Each MMS voice only knows one script. A mixed reply like
    "آپ کا SOP note save ہو گیا"
would come out garbled from either voice alone, so we split the text into runs
of Urdu script and Latin script and let each voice say its own part.
"""
from __future__ import annotations

import re

import numpy as np

from . import config

# Unicode blocks for Arabic script (Urdu uses these)
_ARABIC = "\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"
_URDU_CHAR = re.compile(f"[{_ARABIC}]")
_LATIN_CHAR = re.compile(r"[A-Za-z]")


def split_by_script(text: str) -> list[tuple[str, str]]:
    """'Hello دوست, kaise?' -> [('en', 'Hello'), ('ur', 'دوست,'), ('en', 'kaise?')]

    Spaces, digits and punctuation don't belong to either script, so they stick to
    whatever run they're in. Runs with no letters at all are dropped.
    """
    runs: list[list[str]] = []   # [[lang, text], ...]
    for ch in text:
        lang = "ur" if _URDU_CHAR.match(ch) else "en" if _LATIN_CHAR.match(ch) else None
        if lang is None or (runs and runs[-1][0] == lang):
            if runs:
                runs[-1][1] += ch
            else:
                runs.append([None, ch])
        else:
            if runs and runs[-1][0] is None:   # leading neutral chars join the first real run
                runs[-1][0] = lang
                runs[-1][1] += ch
            else:
                runs.append([lang, ch])
    return [(lang, t.strip()) for lang, t in runs if lang and t.strip()]


def number_words(text: str) -> str:
    """MMS can't read digits, so 20 -> twenty (English runs only)."""
    try:
        from num2words import num2words
    except ImportError:
        return text
    return re.sub(r"\d+", lambda m: num2words(int(m.group())), text)


class Voice:
    def __init__(self, model_id: str):
        from transformers import AutoTokenizer, VitsModel

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=config.MODELS_DIR / "tts")
        self.model = VitsModel.from_pretrained(model_id, cache_dir=config.MODELS_DIR / "tts").eval()
        self.sample_rate = self.model.config.sampling_rate

    def synthesize(self, text: str) -> np.ndarray:
        import torch

        inputs = self.tokenizer(text, return_tensors="pt")
        if inputs["input_ids"].shape[-1] == 0:
            return np.zeros(0, dtype=np.float32)
        with torch.no_grad():
            wav = self.model(**inputs).waveform[0]
        return wav.numpy().astype(np.float32)


class Speaker:
    """Runs on the CPU so the GPU stays free for Whisper and the LLM."""

    def __init__(self):
        self.voices = {"ur": Voice(config.TTS_URDU), "en": Voice(config.TTS_ENGLISH)}

    def render(self, text: str) -> tuple[np.ndarray, int]:
        parts = []
        # Digits become English words BEFORE splitting, so "20 منٹ" is spoken as
        # "twenty" (English voice) + "منٹ" (Urdu voice) instead of the digits being dropped.
        for lang, chunk in split_by_script(number_words(text)):
            parts.append(self.voices[lang].synthesize(chunk))
            parts.append(np.zeros(int(0.08 * self.voices[lang].sample_rate), dtype=np.float32))  # tiny pause
        sr = self.voices["en"].sample_rate  # both MMS voices are 16 kHz
        return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)), sr

    def say(self, text: str, stop=None) -> bool:
        """Speak `text`. Returns False if `stop` (a threading.Event) cut it short."""
        audio, sr = self.render(text)
        return play(audio, sr, stop)


def play(audio: np.ndarray, sr: int, stop=None, block_s: float = 0.05) -> bool:
    """Play in small blocks so we can stop within ~50 ms when you interrupt."""
    import sounddevice as sd

    if audio.size == 0:
        return True
    block = int(sr * block_s)
    with sd.OutputStream(samplerate=sr, channels=1, dtype="float32") as out:
        for i in range(0, audio.size, block):
            if stop is not None and stop.is_set():
                return False
            out.write(audio[i:i + block].reshape(-1, 1))
    return True
