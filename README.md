# Urdu-English Voice Agent

A voice assistant that runs fully on a home PC and understands the way people in Pakistan actually talk: Urdu, English, and both in one sentence ("kal ka SOP reminder set kar do").

> Work in progress. Step 1 of 4: working voice loop with notes and reminders.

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

Design choices worth knowing:
- **Whisper only chooses between Urdu and English.** Spoken Urdu is often detected as Hindi and written in Devanagari script. Detection happens before decoding, so re-running with the right language is almost free.
- **Tool calls are forced into a JSON schema** by llama.cpp's grammar, so a 3B model always produces a valid call.
- **Mixed replies are split by script** so the Urdu voice reads Urdu and the English voice reads English.
- **The mic is muted while the agent speaks**, so it doesn't hear and answer itself.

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
