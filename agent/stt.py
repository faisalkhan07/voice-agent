"""Part 2: UNDERSTAND. Turn your recorded speech into text with Whisper.

The Urdu/Hindi problem: spoken Urdu and Hindi sound almost the same, so Whisper
often labels Urdu speech as Hindi and writes it in Devanagari script. Our LLM and
our Urdu voice expect Urdu script, so we only allow the languages we support.

Trick used here: faster-whisper detects the language *before* it decodes any text.
If it picked something we don't allow, we throw that run away (nothing was decoded
yet, so it costs almost nothing) and decode again with the best allowed language.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .gpu import add_nvidia_dlls


# Whisper learned from subtitles, so for noise (or English forced into Urdu) it can write a
# caption like "[music]" instead of speech. In the first live test a bare "موسیقی" opened YouTube.
CAPTIONS = {"موسیقی", "music", "applause", "تالیاں"}


def is_caption(text: str) -> bool:
    """True if the WHOLE text is just a subtitle caption. "موسیقی لگاؤ" is a real request."""
    return text.strip(" .!?۔؟[]()♪*\n").lower() in CAPTIONS


@dataclass
class Transcript:
    text: str
    language: str       # "ur" or "en"
    detected: str       # what Whisper guessed first, e.g. "hi" (useful for the step 3 benchmark)
    probability: float


EN_CONFIDENT = 0.8   # below this, an "English" guess on mixed speech is usually Urdu with English words


def pick_language(detected: str, all_probs: list[tuple[str, float]] | None,
                  allowed=config.ALLOWED_LANGUAGES) -> str:
    """Return `detected` if allowed, otherwise the allowed language Whisper rated highest.

    Mixed sentences like "آپ کا SOP note save ہو گیا" have enough English words that
    Whisper sometimes calls them English, then writes the Urdu part as garbled
    romanization ("Aka. Subnote save. Hulga."). So English must be a confident guess;
    otherwise we decode as Urdu, which keeps English words readable.
    """
    scores = dict(all_probs or [])
    if detected == "en" and "ur" in allowed and scores and scores.get("en", 1.0) < EN_CONFIDENT:
        return "ur"
    if detected in allowed:
        return detected
    if detected == "hi" and "ur" in allowed:
        scores["ur"] = scores.get("ur", 0) + scores.get("hi", 0)  # Hindi guess almost always means Urdu here
    return max(allowed, key=lambda lang: scores.get(lang, 0.0))


def same_sound(a: np.ndarray | None, b: np.ndarray) -> bool:
    """Same spectrogram? faster-whisper drops the clip's last 10 ms frame in its second call, so allow one."""
    if a is None or a.shape != b.shape:
        return False
    return int((a != b).any(axis=tuple(range(a.ndim - 1))).sum()) <= 1


def reuse_encoder_output(model) -> None:
    """Make Whisper listen to each clip once instead of twice.

    Whisper has an encoder (listens) and a decoder (writes). faster-whisper runs the slow
    encoder once to detect the language and again to write the text. The sound is the same,
    so we keep the last result and hand it back when the same clip comes in again.
    """
    encode, last = model.encode, {}

    def cached(features):
        if not same_sound(last.get("in"), features):
            last["out"], last["in"] = encode(features), features.copy()
        return last["out"]

    model.encode = cached


class SpeechToText:
    def __init__(self, model_name=config.WHISPER_MODEL, device=config.WHISPER_DEVICE):
        add_nvidia_dlls()
        from faster_whisper import WhisperModel

        try:
            self.model = WhisperModel(model_name, device=device,
                                      compute_type=config.WHISPER_COMPUTE if device == "cuda" else "int8",
                                      download_root=str(config.MODELS_DIR / "whisper"))
            self.device = device
        except Exception as e:  # missing CUDA libraries, not enough VRAM, ...
            print(f"[stt] {device} failed ({e}); falling back to CPU with the 'small' model")
            self.model = WhisperModel("small", device="cpu", compute_type="int8",
                                      download_root=str(config.MODELS_DIR / "whisper"))
            self.device = "cpu"

        reuse_encoder_output(self.model)

    def transcribe(self, audio: np.ndarray) -> Transcript:
        segments, info = self.model.transcribe(audio, beam_size=1, vad_filter=False)
        lang = pick_language(info.language, info.all_language_probs)
        if lang != info.language:
            segments, _ = self.model.transcribe(audio, beam_size=1, language=lang)
        text = " ".join(s.text.strip() for s in segments).strip()
        if is_caption(text) and lang == "ur" and info.language == "en":
            # Whisper thought it was English and we overruled it: try English before giving up.
            lang = "en"
            segments, _ = self.model.transcribe(audio, beam_size=1, language="en")
            text = " ".join(s.text.strip() for s in segments).strip()
        if is_caption(text):
            text = ""   # not speech; the main loop ignores empty text
        return Transcript(text=text, language=lang, detected=info.language,
                          probability=float(info.language_probability))
