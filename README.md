# Urdu-English Voice Agent

> A learning project: I tried building this and it is not perfect at all. The assistant part (a small 3B model) still makes mistakes; the measured result is the Whisper fine-tuning.

A voice assistant that runs fully on a home PC and understands the way people in Pakistan actually talk: Urdu, English, and both in one sentence ("kal ka SOP reminder set kar do").

> Fine-tuning Whisper on code-switched speech cut its word error rate from 50% to 23% on a test set and from 57% to 19% on my own voice. See [Results](#results).

## How it works

```
mic -> Silero VAD -> Whisper -> Qwen 3B (decide tool) -> run tool -> Qwen 3B (reply) -> Matcha / MMS voices -> speaker
```

| Part | Model | Runs on | File |
|---|---|---|---|
| Listen | Silero VAD | CPU | `agent/audio.py` |
| Understand | faster-whisper large-v3-turbo, fine-tuned with LoRA, int8 | GPU | `agent/stt.py` |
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

Fine-tuning: upload `notebooks/finetune_whisper_lora.ipynb` to Kaggle (GPU T4, internet on, Save & Run All, about 3 hours). Download `whisper-cs-lora-ct2.zip` from its Output tab and unzip it into `models/`. The agent then uses it automatically.

`python scripts/record_clips_gui.py` is the recorder to use on Windows: it shows Urdu correctly.

## Results

Run on a GTX 1660 Super (6 GB), December 2026.

### Speech to text: fine-tuning Whisper for mixed Urdu-English

`notebooks/finetune_whisper_lora.ipynb` trains LoRA adapters for Whisper large-v3-turbo on the code-switched part of
UrduSpeech, on a free Kaggle T4. The agent uses the result automatically once it is unzipped into
`models/whisper-cs-lora-ct2` (set `VA_WHISPER_MODEL=large-v3-turbo` for the original).

Word error rate, lower is better. Both columns use the agent's own speech code (Urdu/English rule, beam size 1).

| Test set | Original Whisper | **Fine-tuned** |
|---|---|---|
| 200 UrduSpeech test clips (TV, podcasts, vlogs) | 50.4% | **22.6%** |
| same, counting English words in Urdu letters as correct | 45.7% | **20.6%** |
| 40 sentences recorded by me (my voice, my commands) | 56.9% | **18.7%** |
| same, counting English words in Urdu letters as correct | 41.7% | **15.2%** |
| Mixed sentences that came out as an English translation | 79 of 200, 7 of 40 | **0 and 0** |

Plain Whisper with no language rule: 69.0% on the 200 clips, 86.2% on my 40.

Examples from my own clips:

| I said | Original Whisper | Fine-tuned |
|---|---|---|
| یار یہ model بہت slow چل رہا ہے | یا یہ موڈل بہت سلو چل رہا ہے | یار یہ model بہت slow چل رہا ہے |
| Friday کو presentation ہے slides ready کرنی ہیں | The presentation of Friday is ready for the presentation. | Friday کو presentation ہے slides ready کرنی ہیں |
| اپنے GPU کا temperature check کرو | اپنے جی پیو کا ٹیمپریچر چیک کرو | اپنے GPU کا temperature check کرو |
| Kaggle پہ training start ہو گئی ہے کیا | کیا گل پر ٹریننگ سٹارٹ ہو گئی ہے کیا؟ | گگل پہ training start ہو گئی ہے کیا؟ |

Speed is unchanged (about 0.6 s per command on the GPU) and it uses slightly less memory (870 MB instead of 970 MB).

**Training:** 9,000 clips (about 12 hours of speech), 1,200 steps of 16 clips, LoRA rank 32 on the attention layers
(13.1M trainable of 822M parameters, 1.6%), 2 h 43 min of training on one T4, 3 h 4 min for the whole notebook.
Validation loss on 200 held-out clips went down at every check (0.535, 0.513, 0.495, 0.488), so no sign of overfitting.
The fine-tuned model is not published; you create it by running the notebook.

**Things that went wrong and were caught:**
- *Test clips in the training data.* UrduSpeech's test clips come from the same shows as its training clips, and
  15 of the 400 test sentences appear word for word in the training data. The notebook drops every training clip that
  shares a 5-word phrase with any test sentence (407 clips).
- *A display bug that looked like a speech bug.* Windows' terminal, and at first the recorder window, show mixed
  Urdu-English lines in the wrong order. I read 8 sentences in that scrambled order, which made Whisper look worse.
  A right-to-left marker fixed the display; after re-recording those 8, the original Whisper's error rate on my clips
  went from 68.2% to 56.9%, before any training.
- *A converter crash after training.* A tiny end-to-end run on the PC (whisper-tiny, 8 clips) found that the
  conversion step needed a file newer `transformers` no longer writes, before it could fail after 2 GPU hours.

### Choosing the right action

Tool choice on 36 mixed-language commands ([details](results/tool_choice_summary.md)): Qwen2.5-3B 92%, Qwen3-4B 97%.
After fixes from a live test (prompt examples plus word checks in `agent/guards.py`), Qwen2.5-3B got 20 of 20 new
sentences right. Qwen2.5-3B stays the default because Qwen3-4B leaves too little GPU memory next to Whisper. Try it with `--llm`.

### Urdu voice

Matcha vs MMS (set `VA_URDU_TTS=mms` to switch back):
- Listening test (one listener, 6 sentences): Matcha clearer.
- Whisper round-trip on 3 pure Urdu sentences: Matcha perfect, MMS 1 error.
- Matcha needs 0.3 to 0.4 s per pure Urdu sentence on the CPU, MMS 0.7 to 1.4 s.

### Limitations

- **Small tests.** 200 + 40 clips for speech, 36 + 12 + 20 sentences for tool choice. Treat the numbers as rough.
- **The 200 test clips are not fully independent.** They come from the same corpus as the training clips, so speakers
  and recording conditions may overlap even after removing shared sentences. My own 40 clips are the independent test,
  but they are one speaker.
- **Names are still hard:** "Kaggle" comes out as "گگل", "Atif Aslam" as "عاطف حسلم".
- **English-only sentences did not improve** (42% on my 6 English clips, mostly "10" vs "ten" and "Ammi" heard as "him").
  The fine-tuned model also labels every clip as Urdu, so the agent picks its reply language from the words instead.
- **The 3B LLM gets facts wrong** sometimes. It is fine for picking tools, not as a source of knowledge.
- **The English voice and the alternative Urdu voice (Meta MMS) are non-commercial only** (CC-BY-NC-4.0).

## Credits

- Speech data: UrduSpeech corpus by ASLP-lab (CC-BY-4.0), arXiv:2605.17846.
- Urdu voice: [AhsanTalal/urdu-matcha-tts](https://huggingface.co/AhsanTalal/urdu-matcha-tts) (Apache-2.0), trained on UrduSpeech.
- Vocoder: [BSC-LT/vocos-mel-22khz](https://huggingface.co/BSC-LT/vocos-mel-22khz) (Apache-2.0).
- English voice and second Urdu voice: Meta [MMS-TTS](https://huggingface.co/facebook/mms-tts-eng) (CC-BY-NC-4.0, non-commercial use only).
