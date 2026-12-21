"""Download every model once, so the agent runs offline afterwards."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import config  # noqa: E402

# 1. The LLM (skipped if the heatmap project already has it)
if config.LLM_PATH.exists():
    print(f"LLM already at {config.LLM_PATH}")
else:
    from huggingface_hub import hf_hub_download
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {config.LLM_REPO}/{config.LLM_FILE} (~2 GB)...")
    hf_hub_download(config.LLM_REPO, config.LLM_FILE, local_dir=config.MODELS_DIR)

# 2. Whisper (~1.6 GB for large-v3-turbo)
# The fine-tuned Whisper isn't downloadable: you make it with notebooks/finetune_whisper_lora.ipynb.
# The original is always fetched, as the fallback.
print(f"Downloading Whisper {config.BASE_WHISPER}...")
from faster_whisper.utils import download_model  # noqa: E402
download_model(config.BASE_WHISPER, cache_dir=str(config.MODELS_DIR / "whisper"))

# 3. The voices: Matcha for Urdu (~130 MB), MMS for English and as the second Urdu voice (~150 MB each)
from agent.tts import matcha_file  # noqa: E402
for name, repo in config.MATCHA_FILES.items():
    print(f"Downloading Urdu voice file {repo}/{name}...")
    matcha_file(name)
from transformers import AutoTokenizer, VitsModel  # noqa: E402
for model_id in (config.TTS_URDU, config.TTS_ENGLISH):
    print(f"Downloading voice {model_id}...")
    AutoTokenizer.from_pretrained(model_id, cache_dir=config.MODELS_DIR / "tts")
    VitsModel.from_pretrained(model_id, cache_dir=config.MODELS_DIR / "tts")

# 4. Silero VAD ships inside its pip package, nothing to download.
print("All models ready.")
