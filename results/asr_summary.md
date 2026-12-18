# Speech to text on mixed Urdu-English speech

200 random short clips (seed 0) from the UrduSpeech benchmark set (US-benchmark-CS, CC-BY-4.0),
faster-whisper large-v3-turbo, beam size 1, GTX 1660 Super. Lower is better. Run on 2026-12-19.

| Setup | WER | WER, either script | CER |
|---|---|---|---|
| Plain Whisper (picks any language) | 69.0% | 66.1% | 59.5% |
| Our Urdu/English rule | **50.6%** | **45.8%** | **48.4%** |

"Either script" counts "shooting" written as "شوٹنگ" as correct. It matches rough consonant outlines, so it is approximate.

The table used the `int8_float16` setting. The agent now uses `int8_float32` and runs Whisper's encoder once per
clip instead of twice. Our rule on the same 200 clips: WER 50.4%, either script 45.7%, CER 48.0%, so no loss, and
the run took 155 s instead of 505 s.

Whisper's first language guess: English 112, Urdu 57, Hindi 26, other 5. So 31 of 200 (16%) were neither Urdu nor English.

Where our rule helps and where it doesn't (WER):

| First guess | Clips | Plain | Our rule |
|---|---|---|---|
| Urdu | 57 | 31.9% | 31.9% |
| Hindi | 26 | 129.4% | 42.2% |
| English | 112 | 71.5% | 59.6% |

With our rule, 77 clips still came out with no Urdu script at all, often as an English translation (WER 68.1%).
Forcing Urdu on those 77 gives 61.5%, so a language setting alone does not fix mixed speech.
