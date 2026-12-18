"""Step 2 tools: control the PC and the browser.

Safety rule: the LLM never gets to run an arbitrary command. It can only pick a
name from the lists below, and Python decides what that name does. If a 3B model
mishears "open notepad" as "format C:", nothing bad can happen.
"""
from __future__ import annotations

import difflib
import os
import subprocess
import sys
import urllib.parse
import webbrowser
from pathlib import Path

from . import config

# Spoken name -> how to open it. Add your own apps here.
APPS = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "file explorer": "explorer.exe",
    "cursor": r"E:\cursor\Cursor.exe",
    "spotify": "spotify:",            # URI scheme, works if Spotify is installed
    "settings": "ms-settings:",
    "task manager": "taskmgr.exe",
    "steam": "steam:",
}
# Urdu / Roman Urdu spellings people actually say -> the names above
ALIASES = {
    "نوٹ پیڈ": "notepad", "کیلکولیٹر": "calculator", "کرسر": "cursor", "اسپاٹیفائی": "spotify",
    "سپوٹیفائی": "spotify", "سیٹنگز": "settings", "سٹیم": "steam", "explorer": "file explorer",
    "files": "file explorer", "calc": "calculator",
}

SITES = {
    "youtube": "https://www.youtube.com", "github": "https://github.com/faisalkhan07",
    "linkedin": "https://www.linkedin.com/in/faisalkhan4727/", "gmail": "https://mail.google.com",
    "google": "https://www.google.com", "chatgpt": "https://chatgpt.com", "claude": "https://claude.ai",
    "kaggle": "https://www.kaggle.com", "hugging face": "https://huggingface.co",
    "یوٹیوب": "https://www.youtube.com", "گٹ ہب": "https://github.com/faisalkhan07",
    "لنکڈ ان": "https://www.linkedin.com/in/faisalkhan4727/", "جی میل": "https://mail.google.com",
}

PROJECTS_DIR = Path(os.environ.get("VA_PROJECTS_DIR", config.ROOT.parent))


def best_match(name: str, choices, cutoff: float = 0.6) -> str | None:
    """Fuzzy match, because speech-to-text spells things loosely ('note pad', 'spotifi')."""
    name = name.lower().strip().removeprefix("the ").replace("app", "").strip()
    pool = {c.lower(): c for c in choices}
    if name in pool:
        return pool[name]
    for key, original in pool.items():          # "open spotify please" contains "spotify"
        if key in name:
            return original
    hit = difflib.get_close_matches(name, pool.keys(), n=1, cutoff=cutoff)
    return pool[hit[0]] if hit else None


def _launch(target: str):
    if sys.platform == "win32":
        os.startfile(target)  # noqa: S606 - target comes from our own whitelist
    else:
        subprocess.Popen(["xdg-open", target])


def open_app(name: str, launch=_launch) -> str:
    key = best_match(ALIASES.get(name.strip(), name), list(APPS) + list(ALIASES))
    key = ALIASES.get(key, key)
    if key is None:
        return f"Error: I don't know an app called '{name}'. Known apps: {', '.join(APPS)}."
    try:
        launch(APPS[key])
    except OSError as e:
        return f"Error: could not open {key} ({e})."
    return f"Opened {key}."


def open_project(name: str, launch=None) -> str:
    """'open my hallucination project' -> open E:\\Claude Projects\\hallucination-heatmap in Cursor."""
    folders = [p.name for p in PROJECTS_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")]
    words = [w for w in name.lower().replace("project", "").split() if w not in ("my", "the")]
    hit = None
    for f in folders:  # any spoken word that starts a folder-name part counts
        parts = f.lower().replace("_", "-").split("-")
        if any(p.startswith(w) or w.startswith(p) for w in words for p in parts if len(w) > 2):
            hit = f
            break
    hit = hit or best_match(name, folders, cutoff=0.4)
    if hit is None:
        return f"Error: no project matches '{name}'. Projects: {', '.join(folders)}."
    path = str(PROJECTS_DIR / hit)
    if launch is not None:
        launch(path)
    elif Path(APPS["cursor"]).exists():
        subprocess.Popen([APPS["cursor"], path])
    else:
        _launch(path)
    return f"Opened project {hit}."


def open_website(name: str, opener=webbrowser.open) -> str:
    key = best_match(name, SITES)
    if key is None:
        return web_search(name, opener)
    opener(SITES[key])
    return f"Opened {key}."


def web_search(query: str, opener=webbrowser.open) -> str:
    opener("https://www.google.com/search?q=" + urllib.parse.quote(query))
    return f"Searched Google for: {query}"


def youtube(query: str, opener=webbrowser.open) -> str:
    opener("https://www.youtube.com/results?search_query=" + urllib.parse.quote(query))
    return f"Opened YouTube results for: {query}"


def volume(direction: str, steps: int = 5) -> str:
    """Presses the Windows media keys, so no extra library is needed. One step = 2%."""
    d = direction.lower()
    if any(w in d for w in ("mute", "بند", "خاموش")):
        key, n, label = 0xAD, 1, "Toggled mute"
    elif any(w in d for w in ("down", "kam", "کم", "low")):
        key, n, label = 0xAE, steps, "Volume down"
    else:
        key, n, label = 0xAF, steps, "Volume up"
    if sys.platform == "win32":
        import ctypes
        for _ in range(max(1, n)):
            ctypes.windll.user32.keybd_event(key, 0, 0, 0)
            ctypes.windll.user32.keybd_event(key, 0, 2, 0)
    return f"{label}."
