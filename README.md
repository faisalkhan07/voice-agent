# Urdu-English Voice Agent

A voice assistant that runs fully on a home PC and understands the way people in Pakistan actually talk: Urdu, English, and both in one sentence ("kal ka SOP reminder set kar do").

> Work in progress: voice loop, tools and benchmarks are built; Whisper fine-tuning results coming.

## How it works

```
mic -> Silero VAD -> Whisper -> Qwen 3B (decide tool) -> run tool -> Qwen 3B (reply) -> MMS voices -> speaker
```

| Part | Model | Runs on | File |
|---|---|---|---|
| Listen | Silero VAD | CPU | `agent/audio.py` |
| Understand | faster-whisper large-v3-turbo, int8 | GPU | `agent/stt.py` |
| Think | Qwen2.5-3B-Instruct Q4_K_M (llama.cpp) | GPU | `agent/llm.py` |
| Speak | Meta MMS-TTS (Urdu + English) | CPU | `agent/tts.py` |
| Tools | notes, reminders, time | Python | `agent/tools.py` |
| Your files (RAG) | multilingual-e5-small embeddings | CPU | `agent/rag.py` |
| PC + browser | whitelisted apps, projects, sites, volume | Python | `agent/pc.py` |

What you can say:
- "یاد رکھنا کہ کل SOP finish کرنی ہے" / "aaj kya karna hai?" (notes)
- "مجھے بیس منٹ بعد remind کرنا" (reminders, spoken on time)
- "mere CV mein kaunse projects hain?" (answers from files in `docs/`)
- "Cursor کھولو", "open my heatmap project", "YouTube پہ lo-fi لگاؤ", "آواز کم کرو" (PC and browser)

Design choices worth knowing:
- **Whisper only chooses between Urdu and English.** Spoken Urdu is often detected as Hindi and written in Devanagari script. Detection happens before decoding, so re-running with the right language is almost free.
- **Tool calls are forced into a JSON schema** by llama.cpp's grammar, so a 3B model always produces a valid call.
- **Mixed replies are split by script** so the Urdu voice reads Urdu and the English voice reads English.
- **The mic is muted while the agent speaks**, so it doesn't hear and answer itself. With `--barge-in` (and headphones) you can interrupt it instead.
- **Replies are streamed sentence by sentence**: the next sentence is generated and synthesized while the current one plays, so the first words come out much sooner.
- **The LLM can only pick from whitelisted actions.** It never runs a command it wrote itself.

## Run it (Windows, NVIDIA GPU)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install llama-cpp-python==0.3.36 --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
pip install -r requirements.txt

python scripts/download_models.py   # Whisper + voices (+ the LLM if not already present)
python -m pytest tests -q           # fast tests, no models needed
python -m agent.main --text         # type to it first
python -m agent.main                # then talk to it
```

## Benchmarks

```bash
python eval/tool_choice.py <model1.gguf> <model2.gguf>      # does the LLM pick the right tool? (36 mixed-language commands)
python scripts/prepare_urduspeech.py                         # 400 code-switched test clips from UrduSpeech
python eval/asr_benchmark.py data/urduspeech/test.jsonl      # WER / CER / wrong-language rate
python scripts/record_clips.py                               # record 40 of your own test sentences
python eval/asr_benchmark.py data/clips/manifest.jsonl
```

Fine-tuning: `notebooks/finetune_whisper_lora.ipynb` trains a LoRA adapter for Whisper on the code-switched part of UrduSpeech on a free Kaggle GPU, merges it, and converts it to CTranslate2. Unzip the result into `models/` and run with `VA_WHISPER_MODEL=models/whisper-cs-lora-ct2`.

Results: _coming_

## Data credits

UrduSpeech corpus by ASLP-lab (CC-BY-4.0), arXiv:2605.17846.
