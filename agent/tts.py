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


class MatchaVoice:
    """A second Urdu voice: Matcha-TTS, run with onnxruntime on the CPU.

    Two models in a row: Matcha turns letters into a mel spectrogram (a picture of the sound),
    then the Vocos vocoder turns that picture into audio. It only knows Urdu letters, so English
    words still go to the English MMS voice (see split_by_script).
    """

    sample_rate = 22050
    N_FFT, HOP = 1024, 256

    def __init__(self):
        import json

        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        folder = config.MODELS_DIR / "matcha-urdu"

        def get(repo: str, name: str) -> str:
            path = folder / name
            return str(path) if path.exists() else hf_hub_download(repo, name, local_dir=folder)

        with open(get(config.MATCHA_REPO, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        cpu = ["CPUExecutionProvider"]
        self.acoustic = ort.InferenceSession(get(config.MATCHA_REPO, "matcha_tts.onnx"), providers=cpu)
        self.vocoder = ort.InferenceSession(get(config.MATCHA_VOCODER_REPO, "mel_spec_22khz_univ.onnx"),
                                            providers=cpu)

    def synthesize(self, text: str) -> np.ndarray:
        if not _URDU_CHAR.search(text):
            return np.zeros(0, dtype=np.float32)
        ids = [self.vocab.get(ch, self.vocab[" "]) for ch in text]
        x = np.zeros((1, 2 * len(ids) + 1), dtype=np.int64)   # a blank (0) between all letters
        x[0, 1::2] = ids
        mel, mel_lengths = self.acoustic.run(None, {
            "x": x, "x_lengths": np.array([x.shape[1]], dtype=np.int64),
            "scales": np.array([0.667, 1.0], dtype=np.float32)})   # [temperature, length]
        mel = mel[:, :, :int(mel_lengths[0])]
        mag, real, imag = self.vocoder.run(None, {self.vocoder.get_inputs()[0].name: mel.astype(np.float32)})
        return istft_same(mag[0] * (real[0] + 1j * imag[0]), self.N_FFT, self.HOP)


def istft_same(spec: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Inverse STFT with Vocos "same" padding: (n_fft/2+1, frames) -> frames * hop samples."""
    window = np.hanning(n_fft + 1)[:-1]
    frames = np.fft.irfft(spec, n_fft, axis=0).T * window
    size = (len(frames) - 1) * hop + n_fft
    audio, weight = np.zeros(size), np.zeros(size)
    for i, frame in enumerate(frames):       # add the overlapping frames back together
        audio[i * hop:i * hop + n_fft] += frame
        weight[i * hop:i * hop + n_fft] += window ** 2
    pad = (n_fft - hop) // 2
    return (audio[pad:-pad] / np.maximum(weight[pad:-pad], 1e-8)).astype(np.float32)


def resample(audio: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target or audio.size == 0:
        return audio
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(sr, target)
    return resample_poly(audio, target // g, sr // g).astype(np.float32)


class Speaker:
    """Runs on the CPU so the GPU stays free for Whisper and the LLM."""

    def __init__(self, urdu: str = config.URDU_TTS):
        self.voices = {"ur": MatchaVoice() if urdu == "matcha" else Voice(config.TTS_URDU),
                       "en": Voice(config.TTS_ENGLISH)}
        # Both voices must play at one rate. MMS is 16 kHz, Matcha 22.05 kHz: use the higher one.
        self.sample_rate = max(v.sample_rate for v in self.voices.values())

    def render(self, text: str) -> tuple[np.ndarray, int]:
        parts = []
        # Digits become English words BEFORE splitting, so "20 منٹ" is spoken as
        # "twenty" (English voice) + "منٹ" (Urdu voice) instead of the digits being dropped.
        for lang, chunk in split_by_script(number_words(text)):
            voice = self.voices[lang]
            parts.append(resample(voice.synthesize(chunk), voice.sample_rate, self.sample_rate))
            parts.append(np.zeros(int(0.08 * self.sample_rate), dtype=np.float32))  # tiny pause
        return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)), self.sample_rate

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
