"""All settings in one place. Override any of them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("VA_MODELS_DIR", ROOT / "models"))
DATA_DIR = Path(os.environ.get("VA_DATA_DIR", ROOT / "data"))

# --- Listening (microphone + voice activity detection) ---
SAMPLE_RATE = 16000          # Whisper and Silero both expect 16 kHz mono audio
CHUNK = 512                  # Silero VAD looks at 512 samples (= 32 ms) at a time
VAD_THRESHOLD = float(os.environ.get("VA_VAD_THRESHOLD", "0.5"))  # speech probability cut-off
SILENCE_MS = int(os.environ.get("VA_SILENCE_MS", "700"))          # this much silence = you finished
PREROLL_MS = 300             # keep a little audio from just before speech started
MAX_UTTERANCE_S = 15

# --- Speech to text (faster-whisper) ---
# large-v3-turbo is much better at Urdu than "small", and int8 keeps it near 1 GB of VRAM.
# If you trained the fine-tuned version (notebooks/finetune_whisper_lora.ipynb) and unzipped it into
# models/, it is used by default: it halves the errors on mixed Urdu-English speech.
# VA_WHISPER_MODEL=large-v3-turbo goes back to the original.
BASE_WHISPER = "large-v3-turbo"
FINETUNED_WHISPER = MODELS_DIR / "whisper-cs-lora-ct2"
WHISPER_MODEL = os.environ.get("VA_WHISPER_MODEL") or (
    str(FINETUNED_WHISPER) if (FINETUNED_WHISPER / "model.bin").exists() else BASE_WHISPER)
WHISPER_DEVICE = os.environ.get("VA_WHISPER_DEVICE", "cuda")      # falls back to cpu if cuda fails
# On a GTX 1660 Super int8_float32 is clearly faster than int8_float16 (16-bit maths is slow on this card).
WHISPER_COMPUTE = os.environ.get("VA_WHISPER_COMPUTE", "int8_float32")
ALLOWED_LANGUAGES = ("ur", "en")   # stop Whisper from picking Hindi for spoken Urdu

# --- The brain (local LLM via llama.cpp) ---
LLM_REPO = os.environ.get("VA_LLM_REPO", "Qwen/Qwen2.5-3B-Instruct-GGUF")
LLM_FILE = os.environ.get("VA_LLM_FILE", "qwen2.5-3b-instruct-q4_k_m.gguf")
# Reuse the copy from the heatmap project if it is there, so we don't download 2 GB again.
_HEATMAP_COPY = ROOT.parent / "hallucination-heatmap" / "models" / LLM_FILE
LLM_PATH = Path(os.environ.get("VA_LLM_PATH", _HEATMAP_COPY if _HEATMAP_COPY.exists() else MODELS_DIR / LLM_FILE))
LLM_GPU_LAYERS = int(os.environ.get("VA_GPU_LAYERS", "-1"))   # -1 = whole model on GPU

# --- Speaking (text to speech) ---
TTS_URDU = "facebook/mms-tts-urd-script_arabic"
TTS_ENGLISH = "facebook/mms-tts-eng"
# Which Urdu voice: "matcha" (default, clearer and faster in our listening test) or "mms"
URDU_TTS = os.environ.get("VA_URDU_TTS", "matcha").lower()
MATCHA_FILES = {   # file -> Hugging Face repo
    "vocab.json": "AhsanTalal/urdu-matcha-tts",
    "matcha_tts.onnx": "AhsanTalal/urdu-matcha-tts",           # text -> mel spectrogram
    "mel_spec_22khz_univ.onnx": "BSC-LT/vocos-mel-22khz",      # mel spectrogram -> sound
}
