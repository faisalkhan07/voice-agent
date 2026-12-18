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
from .guards import check_call

TOOLS = ["none", "add_note", "list_notes", "remove_note", "set_reminder", "list_reminders", "get_time",
         "search_files", "open_app", "open_project", "open_website", "web_search", "youtube", "volume",
         "unsupported"]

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
- search_files: question about the user's own documents (CV, SOP, notes files). text = the question
- open_app: open a program (notepad, calculator, cursor, spotify, file explorer, settings, steam). text = app name in English
- open_project: open one of the user's coding projects. text = project name
- open_website: open a website (youtube, github, linkedin, gmail, kaggle...). text = site name
- web_search: ONLY when the user says to google/search/look up something on the web. text = search query
- youtube: search or play something on YouTube. text = what to play
- volume: change volume. text = "up", "down" or "mute", number = steps (default 5)
- unsupported: the user wants an ACTION no tool above can do (send a WhatsApp message or email, make a call, order food, delete files)
- none: anything else (chat, greetings, questions about the world or the meaning of something)

Examples:
"remember that I have to finish my SOP tomorrow" -> {"tool": "add_note", "text": "finish my SOP tomorrow", "number": 0}
"یاد رکھنا کہ کل SOP ختم کرنی ہے" -> {"tool": "add_note", "text": "کل SOP ختم کرنی ہے", "number": 0}
"آج کیا کرنا ہے؟" -> {"tool": "list_notes", "text": "", "number": 0}
"مجھے 20 منٹ بعد یاد دلانا کہ چائے بنانی ہے" -> {"tool": "set_reminder", "text": "چائے بنانی ہے", "number": 20}
"remind me in an hour to call Ali" -> {"tool": "set_reminder", "text": "call Ali", "number": 60}
"note number 2 ho gaya" -> {"tool": "remove_note", "text": "", "number": 2}
"mere CV mein kaunse projects hain?" -> {"tool": "search_files", "text": "which projects are in my CV", "number": 0}
"میری SOP میں ریسرچ کے بارے میں کیا لکھا ہے؟" -> {"tool": "search_files", "text": "research in my SOP", "number": 0}
"نوٹ پیڈ کھولو" -> {"tool": "open_app", "text": "notepad", "number": 0}
"open my hallucination project" -> {"tool": "open_project", "text": "hallucination", "number": 0}
"یوٹیوب پہ lo-fi music لگاؤ" -> {"tool": "youtube", "text": "lo-fi music", "number": 0}
"google karo masters in AI Germany deadlines" -> {"tool": "web_search", "text": "masters in AI Germany deadlines", "number": 0}
"LinkedIn کھولو" -> {"tool": "open_website", "text": "linkedin", "number": 0}
"آواز کم کرو" -> {"tool": "volume", "text": "down", "number": 5}
"what is a transformer?" -> {"tool": "none", "text": "", "number": 0}
"what is LoRA?" -> {"tool": "none", "text": "", "number": 0}
"explain attention in simple words" -> {"tool": "none", "text": "", "number": 0}
"آپ کیسے ہیں؟" -> {"tool": "none", "text": "", "number": 0}
"اس کا کیا مطلب ہوتا ہے؟" -> {"tool": "none", "text": "", "number": 0}
"کیا مریخ پر پانی ہے؟" -> {"tool": "none", "text": "", "number": 0}
"مجھے آج کے کام بتاؤ" -> {"tool": "list_notes", "text": "", "number": 0}
"Sara ko WhatsApp pe message bhejo" -> {"tool": "unsupported", "text": "send a WhatsApp message", "number": 0}"""

REPLY_PROMPT = """You are a friendly voice assistant for Faisal, an AI engineer in Pakistan. Your reply will be spoken aloud.
When a term could mean several things (transformer, model, attention, token), assume the AI / machine learning meaning.
Rules:
- Reply in the user's language. If the user wrote in Urdu script, reply in Urdu script (common English words like SOP or GitHub may stay in English). If the user wrote English, reply in English.
- One or two short sentences. No lists, no markdown, no emojis.
- You can't send messages or emails, make calls, or order things. Never say you did or will. You can take notes, set reminders, search the user's files, and open apps and websites.
- If a tool result is given, base your reply on it and don't invent anything else.
Current time: {now}"""


class Brain:
    def __init__(self, model_path=None, n_gpu_layers=config.LLM_GPU_LAYERS):
        from pathlib import Path
        model_path = Path(model_path or config.LLM_PATH)
        add_nvidia_dlls()
        from llama_cpp import Llama

        if not model_path.exists():
            raise FileNotFoundError(f"LLM not found at {model_path}. Run: python scripts/download_models.py")
        self.llm = Llama(model_path=str(model_path), n_gpu_layers=n_gpu_layers, n_ctx=4096, verbose=False)
        self.history: list[dict] = []   # recent conversation, so follow-ups make sense
        # Qwen3 "thinks" out loud before answering unless told not to. Too slow for a voice agent.
        self.no_think = "qwen3" in model_path.name.lower()
        # Prompt snapshot. The long "decide" instructions are identical every turn, but the model
        # alternates between two prompts (decide / reply), which throws the processed one away.
        # So we process it once here, save the model's state, and restore it before each decide.
        # GTX 1660 Super: about 4.0 s -> 1.5 s per decide (LlamaRAMCache: 1.7 s).
        self._decide_state = None
        self.decide("hello")
        self._decide_state = self.llm.save_state()

    def decide(self, user_text: str) -> dict:
        """The LLM's choice, corrected by the simple word checks in guards.py."""
        return check_call(self.decide_raw(user_text), user_text)

    def decide_raw(self, user_text: str) -> dict:
        if self._decide_state is not None:
            self.llm.load_state(self._decide_state)
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": DECIDE_PROMPT},
                      {"role": "user", "content": user_text}],
            response_format={"type": "json_object", "schema": DECIDE_SCHEMA},
            temperature=0.0, max_tokens=100,
        )
        return parse_decision(out["choices"][0]["message"]["content"])

    def _reply_messages(self, user_text: str, tool_result: str | None, lang: str) -> list[dict]:
        system = REPLY_PROMPT.format(now=datetime.now().strftime("%I:%M %p, %A %d %B %Y"))
        if self.no_think:
            system += "\n/no_think"
        language = "URDU (Urdu script)" if lang == "ur" else "ENGLISH"
        content = f"{user_text}\n\n[Reply ONLY in {language}.]"
        if tool_result is not None:
            content = f"{user_text}\n\n[Tool result: {tool_result}]\n[Reply ONLY in {language}, using only the tool result.]"
        # Old turns made the 3B model mix up details ("drink water" for a SOP note), so a reply
        # that is based on a tool result gets no history at all.
        history = [] if tool_result is not None else self.history[-4:]
        return [{"role": "system", "content": system}, *history, {"role": "user", "content": content}]

    def reply(self, user_text: str, tool_result: str | None, lang: str = "en") -> str:
        messages = self._reply_messages(user_text, tool_result, lang)
        out = self.llm.create_chat_completion(messages=messages, temperature=0.3, max_tokens=120)
        text = "".join(drop_thinking([out["choices"][0]["message"]["content"] or ""])).strip()
        self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": text}]
        return text

    def reply_stream(self, user_text: str, tool_result: str | None, lang: str = "en"):
        """Like reply(), but yields one sentence at a time as the model writes it.

        Why: speaking can start as soon as the FIRST sentence is ready instead of
        waiting for the whole answer. This is the biggest latency win in step 2.
        """
        messages = self._reply_messages(user_text, tool_result, lang)
        stream = self.llm.create_chat_completion(messages=messages, temperature=0.3, max_tokens=120, stream=True)
        splitter, full = SentenceSplitter(), []
        for token in drop_thinking(p["choices"][0]["delta"].get("content") or "" for p in stream):
            full.append(token)
            yield from splitter.feed(token)
        yield from splitter.flush()
        self.history += [{"role": "user", "content": user_text},
                         {"role": "assistant", "content": "".join(full).strip()}]


def drop_thinking(tokens):
    """Remove a leading <think>...</think> block from a token stream (Qwen3 sends an empty one
    even with /no_think). Everything after it passes straight through, so streaming stays fast."""
    buf, done = "", False
    for token in tokens:
        if done:
            yield token
            continue
        buf += token
        start = buf.lstrip()
        if start.startswith("<think>"):
            if "</think>" not in start:
                continue
            buf = start.split("</think>", 1)[1].lstrip()
            if not buf:             # swallow the blank lines that follow the block
                buf = "<think></think>"
                continue
        elif "<think>".startswith(start):   # could still turn into <think>
            continue
        done = True
        yield buf
    if not done and not buf.lstrip().startswith("<think>"):
        yield buf


class SentenceSplitter:
    """Collects streamed tokens and releases whole sentences (English . ! ? and Urdu ۔ ؟)."""

    ENDS = ".!?۔؟\n"

    def __init__(self, min_chars: int = 12):
        self.buf = ""
        self.min_chars = min_chars   # don't speak tiny fragments like "Dr." on their own

    def feed(self, token: str):
        self.buf += token
        while True:
            cut = next((i for i, ch in enumerate(self.buf) if ch in self.ENDS and i + 1 >= self.min_chars), None)
            if cut is None:
                return
            sentence, self.buf = self.buf[:cut + 1].strip(), self.buf[cut + 1:]
            if any(ch.isalnum() for ch in sentence):   # skip leftovers like a lone closing quote
                yield sentence

    def flush(self):
        if any(ch.isalnum() for ch in self.buf):
            yield self.buf.strip()
        self.buf = ""


def parse_decision(raw: str) -> dict:
    """The grammar makes this valid JSON, but we still guard against surprises."""
    try:
        call = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"tool": "none", "text": "", "number": 0}
    if call.get("tool") not in TOOLS:
        call["tool"] = "none"
    return call
