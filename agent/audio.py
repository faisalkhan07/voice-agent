"""Part 1: LISTEN. Record from the mic and cut out just the parts where you speak.

How it works:
  - The mic streams audio in 32 ms chunks.
  - Silero VAD gives each chunk a "speech probability" between 0 and 1.
  - A small state machine turns those chunk scores into whole utterances:
        waiting --(speech)--> recording --(0.7 s of silence)--> done
"""
from __future__ import annotations

import collections
import queue
import threading

import numpy as np

from . import config


class Segmenter:
    """Turns a stream of (chunk, speech_probability) into finished utterances.

    Kept separate from the mic and the VAD model so it can be tested with fake numbers.
    """

    def __init__(self, threshold=config.VAD_THRESHOLD, silence_ms=config.SILENCE_MS,
                 preroll_ms=config.PREROLL_MS, max_s=config.MAX_UTTERANCE_S,
                 chunk=config.CHUNK, sr=config.SAMPLE_RATE):
        chunk_ms = 1000 * chunk / sr
        self.threshold = threshold
        self.silence_chunks = int(silence_ms / chunk_ms)
        self.max_chunks = int(max_s * 1000 / chunk_ms)
        self.preroll = collections.deque(maxlen=int(preroll_ms / chunk_ms))
        self.reset()

    def reset(self):
        self.recording = False
        self.frames: list[np.ndarray] = []
        self.silent_run = 0
        self.preroll.clear()

    def push(self, chunk: np.ndarray, prob: float) -> np.ndarray | None:
        """Feed one chunk. Returns the full utterance when one just ended, else None."""
        is_speech = prob >= self.threshold
        if not self.recording:
            self.preroll.append(chunk)
            if is_speech:  # you started talking: keep the pre-roll so the first syllable isn't cut
                self.recording = True
                self.frames = list(self.preroll)
                self.silent_run = 0
            return None

        self.frames.append(chunk)
        self.silent_run = 0 if is_speech else self.silent_run + 1
        if self.silent_run >= self.silence_chunks or len(self.frames) >= self.max_chunks:
            audio = np.concatenate(self.frames)
            self.reset()
            return audio
        return None


class Listener:
    """Mic + Silero VAD + Segmenter. Call `next_utterance()` to wait for you to say something."""

    def __init__(self):
        import sounddevice as sd
        from silero_vad import load_silero_vad

        self.vad = load_silero_vad()
        self.segmenter = Segmenter()
        self.muted = threading.Event()   # set while the agent is speaking (see main.py)
        self._chunks: queue.Queue[np.ndarray] = queue.Queue()
        self.stream = sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1, dtype="float32",
                                     blocksize=config.CHUNK, callback=self._on_audio)
        self.stream.start()

    def _on_audio(self, indata, frames, time_info, status):
        # Runs on the audio thread: do as little as possible, just hand the chunk over.
        self._chunks.put(indata[:, 0].copy())

    def next_utterance(self) -> np.ndarray:
        import torch

        while True:
            chunk = self._chunks.get()
            if self.muted.is_set():
                # The agent is talking. Throw mic audio away so it doesn't hear itself.
                self.segmenter.reset()
                self.vad.reset_states()
                continue
            prob = self.vad(torch.from_numpy(chunk), config.SAMPLE_RATE).item()
            utterance = self.segmenter.push(chunk, prob)
            if utterance is not None:
                self.vad.reset_states()
                return utterance

    def flush(self):
        """Drop any audio that piled up (e.g. while the agent was speaking)."""
        while not self._chunks.empty():
            self._chunks.get_nowait()
        self.segmenter.reset()
