# Urdu-English Voice Agent

A voice assistant that runs fully on a home PC and understands the way people in Pakistan actually talk: Urdu, English, and both in one sentence ("kal ka SOP reminder set kar do").

> Work in progress: voice loop, tools and benchmarks are built; Whisper fine-tuning results coming.

## How it works

```
mic -> Silero VAD -> Whisper -> Qwen 3B (decide tool) -> run tool -> Qwen 3B (reply) -> Matcha / MMS voices -> speaker
```

| Part | Model | Runs on | File |
|---|---|---|---|
| Listen | Silero VAD | CPU | `agent/audio.py` |
| Understand | faster-whisper large-v3-turbo, int8 | GPU | `agent/stt.py` |
| Think | Qwen2.5-3B-Instruct Q4_K_M (llama.cpp) | GPU | `agent/llm.py` |
| Speak (Urdu) | Matcha-TTS + Vocos vocoder, ONNX | CPU | `agent/tts.py` |
| Speak (English) | Meta MMS-TTS | CPU | `agent/tts.py` |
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
- **Whisper listens to each clip once.** The result of language detection is reused for writing the text. With `int8_float32` this cut listening from about 2.5 s to 0.8 s on a GTX 1660 Super.
- **Plain code double-checks the LLM's choice** (`agent/guards.py`): no Google search unless you asked for one, no reminder without a time, and a clear "I can't do that" for messages and calls.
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

## Results so far

Run on a GTX 1660 Super. Whisper fine-tuning results are still to come.

**Speech to text** on 200 code-switched UrduSpeech clips ([details](results/asr_summary.md)):

| Setup | WER | CER |
|---|---|---|
| Plain Whisper large-v3-turbo | 69.0% | 59.5% |
| With our Urdu/English rule | **50.6%** | **48.4%** |

Mixed speech is still hard: 77 of the 200 clips came out with no Urdu script at all, often as an English translation.

**Tool choice** on 36 mixed-language commands ([details](results/tool_choice_summary.md)): Qwen2.5-3B 92%, Qwen3-4B 97%. After fixes from a live test (prompt examples plus word checks in `agent/guards.py`), Qwen2.5-3B got 20 of 20 new sentences right. Qwen2.5-3B stays the default because Qwen3-4B leaves too little GPU memory next to Whisper. Try it with `--llm`.

**Urdu voice**, Matcha vs MMS. Set `VA_URDU_TTS=mms` to switch back:
- User listening test (one listener, 6 sentences): Matcha clearer.
- Whisper round-trip on 3 pure Urdu sentences: Matcha perfect, MMS 1 error.
- Matcha needs 0.3 to 0.4 s per pure Urdu sentence on the CPU, MMS 0.7 to 1.4 s.

## Credits

- Speech data: UrduSpeech corpus by ASLP-lab (CC-BY-4.0), arXiv:2605.17846.
- Urdu voice: [AhsanTalal/urdu-matcha-tts](https://huggingface.co/AhsanTalal/urdu-matcha-tts) (Apache-2.0), trained on UrduSpeech.
- Vocoder: [BSC-LT/vocos-mel-22khz](https://huggingface.co/BSC-LT/vocos-mel-22khz) (Apache-2.0).
- English voice and second Urdu voice: Meta [MMS-TTS](https://huggingface.co/facebook/mms-tts-eng) (CC-BY-NC-4.0, non-commercial use only).
