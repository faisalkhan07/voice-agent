# Tool choice

## After the second live test

Qwen2.5-3B with new prompt examples and simple word checks in code (`agent/guards.py`), same day:

| Test sentences | LLM + word checks | LLM alone |
|---|---|---|
| Original 36 + 12 added after the live test | 48/48 | 45/48 |
| 20 new sentences, written after the fixes and not used to tune them | 20/20 | 19/20 |

The 48 were used to tune the fixes, so 48/48 is not a fair accuracy estimate. All sets are small.

## Earlier comparison: Qwen2.5-3B vs Qwen3-4B

36 hand-written sentences (English, Urdu script, Roman Urdu). Both models Q4_K_M, fully on a GTX 1660 Super.
Run on 2026-12-19 with `python eval/tool_choice.py <model> <model>`.

| Model | Right tool | Numbers right (model alone) | Median time |
|---|---|---|---|
| qwen2.5-3b-instruct-q4_k_m.gguf | 92% (33/36) | 5/6 | 1399 ms |
| Qwen3-4B-Q4_K_M.gguf | 97% (35/36) | 4/6 | 1988 ms |

The wrong numbers were all reminder durations. `agent/duration.py` reads the duration from the spoken words, and gets all 4 durations in this set right.

## Misses

**qwen2.5-3b-instruct-q4_k_m.gguf**

- "don't let me forget to email Professor Ahmed": expected `add_note`, got `set_reminder`
- "لکھ لو کہ امی کی دوائی لانی ہے": expected `add_note`, got `set_reminder`
- "explain what LoRA fine-tuning is in simple words": expected `none`, got `web_search`

**Qwen3-4B-Q4_K_M.gguf**

- "لکھ لو کہ امی کی دوائی لانی ہے": expected `add_note`, got `set_reminder`

Small set, one run: treat the gap (2 sentences) as a hint, not proof.
