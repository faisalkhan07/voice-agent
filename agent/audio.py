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


def load_vad():
    """Silero VAD. The default TorchScript build can fail to load on some torch versions,
    so fall back to the ONNX build (same model, runs on onnxruntime)."""
    from silero_vad import load_silero_vad

    try:
        return load_silero_vad()
    except Exception as e:  # noqa: BLE001
        print(f"[audio] TorchScript VAD failed ({type(e).__name__}); using the ONNX build")
        return load_silero_vad(onnx=True)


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
    """Mic + Silero VAD + Segmenter, running on its own thread.

    Normal mode: finished utterances land in a queue; `next_utterance()` waits for one.
    While the agent speaks (`speaking` is set):
      - barge_in=False: mic audio is thrown away so the agent can't hear itself.
      - barge_in=True:  we keep listening with a stricter threshold. If you talk for
        ~0.3 s, `interrupted` is set (main.py stops the playback) and what you say is
        recorded as your next utterance. Use headphones, otherwise the agent's own
        voice coming out of the speakers can trigger it.
    """

    BARGE_IN_THRESHOLD = 0.8
    BARGE_IN_CHUNKS = 10   # 10 x 32 ms = 0.32 s of clear speech

    def __init__(self, barge_in: bool = False):
        import sounddevice as sd
        self.vad = load_vad()
        self.segmenter = Segmenter()
        self.barge_in = barge_in
        self.speaking = threading.Event()
        self.interrupted = threading.Event()
        self._chunks: queue.Queue[np.ndarray] = queue.Queue()
        self.utterances: queue.Queue[np.ndarray] = queue.Queue()
        self.stream = sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1, dtype="float32",
                                     blocksize=config.CHUNK, callback=self._on_audio)
        self.stream.start()
        threading.Thread(target=self._worker, daemon=True).start()

    def _on_audio(self, indata, frames, time_info, status):
        # Runs on the audio thread: do as little as possible, just hand the chunk over.
        self._chunks.put(indata[:, 0].copy())

    def _worker(self):
        import torch

        loud_run = 0
        while True:
            chunk = self._chunks.get()
            if self.speaking.is_set() and not self.interrupted.is_set():
                if not self.barge_in:
                    self.segmenter.reset()
                    continue
                prob = self.vad(torch.from_numpy(chunk), config.SAMPLE_RATE).item()
                loud_run = loud_run + 1 if prob >= self.BARGE_IN_THRESHOLD else 0
                if loud_run >= self.BARGE_IN_CHUNKS:
                    self.interrupted.set()   # main.py sees this and stops talking
                    loud_run = 0
                    self.segmenter.push(chunk, 1.0)  # start recording (pre-roll holds the first 0.3 s)
                else:
                    self.segmenter.preroll.append(chunk)
                continue
            prob = self.vad(torch.from_numpy(chunk), config.SAMPLE_RATE).item()
            utterance = self.segmenter.push(chunk, prob)
            if utterance is not None:
                self.vad.reset_states()
                self.utterances.put(utterance)

    def next_utterance(self) -> np.ndarray:
        return self.utterances.get()

    def flush(self):
        """Drop utterances that piled up (e.g. echo picked up while the agent was speaking)."""
        while not self.utterances.empty():
            self.utterances.get_nowait()
