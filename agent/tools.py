"""Part 5: THE AGENT'S HANDS. Plain Python functions the LLM can ask us to run.

The LLM never runs code itself. It only says "please call add_note with this text",
we run the function, and we show it the result so it can reply to you.

Every tool returns a short string: that's what the LLM sees in its second pass.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import config


class JsonStore:
    """A list saved to a JSON file, so notes survive a restart."""

    def __init__(self, path: Path):
        self.path = path
        self.items: list[dict] = json.loads(path.read_text("utf-8")) if path.exists() else []

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.items, ensure_ascii=False, indent=2), "utf-8")


class Notes:
    def __init__(self, path: Path = config.DATA_DIR / "notes.json"):
        self.store = JsonStore(path)

    def add(self, text: str) -> str:
        if not text.strip():
            return "Error: the note was empty."
        self.store.items.append({"text": text.strip(), "added": datetime.now().isoformat(timespec="minutes")})
        self.store.save()
        return f"Saved note #{len(self.store.items)}: {text.strip()}"

    def list(self) -> str:
        if not self.store.items:
            return "There are no notes."
        return "Notes:\n" + "\n".join(f"{i}. {n['text']}" for i, n in enumerate(self.store.items, 1))

    def done(self, number: int) -> str:
        if not 1 <= number <= len(self.store.items):
            return f"Error: there is no note #{number}. There are {len(self.store.items)} notes."
        removed = self.store.items.pop(number - 1)
        self.store.save()
        return f"Removed note: {removed['text']}"


class Reminders:
    """Reminders fire on a background thread, so the agent can speak up on its own.

    `on_fire` is called with the reminder text when one is due (main.py makes it speak).
    """

    def __init__(self, on_fire: Callable[[str], None], path: Path = config.DATA_DIR / "reminders.json",
                 clock: Callable[[], float] = time.time):
        self.store = JsonStore(path)
        self.on_fire = on_fire
        self.clock = clock
        self.lock = threading.Lock()

    def add(self, text: str, minutes: float) -> str:
        if minutes <= 0:
            return "Error: the reminder time must be in the future."
        due = self.clock() + minutes * 60
        with self.lock:
            self.store.items.append({"text": text.strip(), "due": due})
            self.store.save()
        at = datetime.fromtimestamp(due).strftime("%I:%M %p")
        return f"Reminder set for {at} ({minutes:g} minutes from now): {text.strip()}"

    def list(self) -> str:
        if not self.store.items:
            return "There are no reminders."
        lines = [f"- {datetime.fromtimestamp(r['due']).strftime('%I:%M %p')}: {r['text']}"
                 for r in sorted(self.store.items, key=lambda r: r["due"])]
        return "Reminders:\n" + "\n".join(lines)

    def check(self) -> None:
        """Fire everything that is due. Called every second by the background thread."""
        now = self.clock()
        with self.lock:
            due = [r for r in self.store.items if r["due"] <= now]
            if not due:
                return
            self.store.items = [r for r in self.store.items if r["due"] > now]
            self.store.save()
        for r in due:
            self.on_fire(r["text"])

    def start(self) -> None:
        def loop():
            while True:
                self.check()
                time.sleep(1)
        threading.Thread(target=loop, daemon=True).start()


class Toolbox:
    """Maps the tool names the LLM can choose to the Python that runs them."""

    def __init__(self, notes: Notes, reminders: Reminders, docs=None):
        self.notes, self.reminders = notes, reminders
        self.waiting_for_note = False   # we asked "what should I write?" and expect the answer next
        self._docs = docs   # DocSearch, loaded on first use (the embedding model takes a few seconds)

    def docs(self):
        if self._docs is None:
            from .rag import DocSearch
            self._docs = DocSearch()
        return self._docs

    def run(self, call: dict, user_text: str = "") -> str | None:
        """Run the LLM's chosen tool. Returns None when no tool was needed.

        `user_text` lets us double-check numbers: the LLM picks WHAT to do, but durations
        come from the words you actually said (see duration.py).
        """
        from . import pc
        from .duration import parse_duration_minutes
        from .guards import is_empty_note

        if self.waiting_for_note:
            self.waiting_for_note = False
            # The answer to "what should I write?". Any other clear command still wins.
            if call.get("tool", "none") in ("none", "add_note", "unsupported") and not is_empty_note(user_text):
                call.update(tool="add_note", text=user_text.strip(), number=0)
                return self.notes.add(user_text)

        tool = call.get("tool", "none")
        text = str(call.get("text", "")).strip()
        number = call.get("number", 0) or 0
        if tool == "add_note":
            if is_empty_note(user_text or text):
                self.waiting_for_note = True
                return "Ask: what should the note say?"
            return self.notes.add(text)
        if tool == "unsupported":
            return "Error: there is no tool for that."
        if tool == "list_notes":
            return self.notes.list()
        if tool == "remove_note":
            return self.notes.done(int(number))
        if tool == "set_reminder":
            heard = parse_duration_minutes(user_text)
            if heard is not None:
                number = call["number"] = heard
            return self.reminders.add(text or "Reminder", float(number))
        if tool == "list_reminders":
            return self.reminders.list()
        if tool == "get_time":
            return "It is " + datetime.now().strftime("%I:%M %p on %A, %d %B %Y")
        if tool == "search_files":
            return self.docs().search(text)
        if tool == "open_app":
            return pc.open_app(text)
        if tool == "open_project":
            return pc.open_project(text)
        if tool == "open_website":
            return pc.open_website(text)
        if tool == "web_search":
            return pc.web_search(text)
        if tool == "youtube":
            return pc.youtube(text)
        if tool == "volume":
            return pc.volume(text, int(number) or 5)
        return None
