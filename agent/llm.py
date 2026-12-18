"""Part 3: THINK. The local LLM (Qwen2.5-3B via llama.cpp) in two passes.

Pass 1, DECIDE: the model must answer in a fixed JSON shape saying which tool to use.
    We pass a JSON schema to llama.cpp, which turns it into a *grammar*: at every step
    the model is only allowed to pick tokens that keep the output valid JSON matching
    the schema. So a small 3B model can't ramble or invent a tool that doesn't exist.

Pass 2, REPLY: the model sees what the tool returned and writes a short spoken reply.

This is the same idea as "function calling" in ChatGPT or Claude, built by hand.
"""
from __future__ import annotations

import json
from datetime import datetime

from . import config
from .gpu import add_nvidia_dlls

TOOLS = ["none", "add_note", "list_notes", "remove_note", "set_reminder", "list_reminders", "get_time"]

DECIDE_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": TOOLS},
        "text": {"type": "string"},
        "number": {"type": "number"},
    },
    "required": ["tool", "text", "number"],
}

DECIDE_PROMPT = """You pick which tool a voice assistant should use. The user speaks Urdu, English, or a mix.
Answer ONLY with JSON: {"tool": ..., "text": ..., "number": ...}

Tools:
- add_note: save a note or task. text = the note, in the user's words. number = 0
- list_notes: read back notes / to-do list. text = "", number = 0
- remove_note: delete a finished note. number = the note's number
- set_reminder: remind later. text = what to remind about, number = MINUTES from now (1 hour = 60)
- list_reminders: say which reminders are set
- get_time: current time or date
- none: anything else (chat, questions, greetings)

Examples:
"remember that I have to finish my SOP tomorrow" -> {"tool": "add_note", "text": "finish my SOP tomorrow", "number": 0}
"یاد رکھنا کہ کل SOP ختم کرنی ہے" -> {"tool": "add_note", "text": "کل SOP ختم کرنی ہے", "number": 0}
"آج کیا کرنا ہے؟" -> {"tool": "list_notes", "text": "", "number": 0}
"مجھے 20 منٹ بعد یاد دلانا کہ چائے بنانی ہے" -> {"tool": "set_reminder", "text": "چائے بنانی ہے", "number": 20}
"remind me in an hour to call Ali" -> {"tool": "set_reminder", "text": "call Ali", "number": 60}
"note number 2 ho gaya" -> {"tool": "remove_note", "text": "", "number": 2}
"what is a transformer?" -> {"tool": "none", "text": "", "number": 0}"""

REPLY_PROMPT = """You are a friendly voice assistant. Your reply will be spoken aloud.
Rules:
- Reply in the user's language. If the user wrote in Urdu script, reply in Urdu script (common English words like SOP or GitHub may stay in English). If the user wrote English, reply in English.
- One or two short sentences. No lists, no markdown, no emojis.
- If a tool result is given, base your reply on it and don't invent anything else.
Current time: {now}"""


class Brain:
    def __init__(self, model_path=config.LLM_PATH, n_gpu_layers=config.LLM_GPU_LAYERS):
        add_nvidia_dlls()
        from llama_cpp import Llama

        if not model_path.exists():
            raise FileNotFoundError(f"LLM not found at {model_path}. Run: python scripts/download_models.py")
        self.llm = Llama(model_path=str(model_path), n_gpu_layers=n_gpu_layers, n_ctx=4096, verbose=False)
        self.history: list[dict] = []   # recent conversation, so follow-ups make sense

    def decide(self, user_text: str) -> dict:
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": DECIDE_PROMPT},
                      {"role": "user", "content": user_text}],
            response_format={"type": "json_object", "schema": DECIDE_SCHEMA},
            temperature=0.0, max_tokens=100,
        )
        return parse_decision(out["choices"][0]["message"]["content"])

    def reply(self, user_text: str, tool_result: str | None) -> str:
        system = REPLY_PROMPT.format(now=datetime.now().strftime("%I:%M %p, %A %d %B %Y"))
        content = user_text if tool_result is None else f"{user_text}\n\n[Tool result: {tool_result}]"
        messages = [{"role": "system", "content": system}, *self.history[-6:],
                    {"role": "user", "content": content}]
        out = self.llm.create_chat_completion(messages=messages, temperature=0.3, max_tokens=120)
        text = (out["choices"][0]["message"]["content"] or "").strip()
        self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": text}]
        return text


def parse_decision(raw: str) -> dict:
    """The grammar makes this valid JSON, but we still guard against surprises."""
    try:
        call = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"tool": "none", "text": "", "number": 0}
    if call.get("tool") not in TOOLS:
        call["tool"] = "none"
    return call
