"""Fast tests for step 2 parts. No models, nothing actually opens."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import pc  # noqa: E402
from agent.llm import SentenceSplitter  # noqa: E402
from agent.rag import chunk_text, top_k  # noqa: E402


def test_sentence_splitter_streams_english_and_urdu():
    sp = SentenceSplitter()
    out = []
    for tok in ["Your note ", "is saved. ", "آپ کا کام ", "ہو گیا۔ ", "Any", "thing else?"]:
        out += list(sp.feed(tok))
    out += list(sp.flush())
    assert out == ["Your note is saved.", "آپ کا کام ہو گیا۔", "Anything else?"]


def test_sentence_splitter_skips_tiny_fragments():
    sp = SentenceSplitter()
    assert list(sp.feed("Dr. Ahmed is here.")) == ["Dr. Ahmed is here."]


def test_chunk_text_overlaps():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(text, size=200, overlap=50)
    assert len(chunks) > 3 and all(len(c) <= 200 for c in chunks)
    assert chunks[0].split()[-1] in chunks[1]      # overlap keeps the boundary word


def test_top_k_is_cosine():
    m = np.array([[1, 0], [0, 1], [0.7071, 0.7071]], dtype=np.float32)
    assert top_k(np.array([0, 1], dtype=np.float32), m, 2) == [1, 2]


def test_open_app_fuzzy_and_urdu():
    opened = []
    assert pc.open_app("note pad", launch=opened.append) == "Opened notepad."
    assert pc.open_app("کرسر", launch=opened.append) == "Opened cursor."
    assert pc.open_app("Spotify please", launch=opened.append) == "Opened spotify."
    assert "Error" in pc.open_app("format c drive", launch=opened.append)
    assert opened == ["notepad.exe", r"E:\cursor\Cursor.exe", "spotify:"]


def test_open_project(tmp_path, monkeypatch):
    for name in ("hallucination-heatmap", "voice-agent"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(pc, "PROJECTS_DIR", tmp_path)
    opened = []
    assert pc.open_project("my hallucination project", launch=opened.append) == "Opened project hallucination-heatmap."
    assert pc.open_project("heatmap", launch=opened.append) == "Opened project hallucination-heatmap."
    assert pc.open_project("voice agent", launch=opened.append) == "Opened project voice-agent."


def test_web_urls():
    urls = []
    pc.youtube("lo-fi music", opener=urls.append)
    pc.open_website("linked in", opener=urls.append)
    pc.open_website("masters in germany", opener=urls.append)   # unknown site -> Google search
    assert urls[0] == "https://www.youtube.com/results?search_query=lo-fi%20music"
    assert "linkedin.com" in urls[1]
    assert urls[2].startswith("https://www.google.com/search?q=masters")


def test_asr_metrics_normalize_urdu_variants():
    from eval.asr_benchmark import error_rates, normalize
    assert normalize("كيا، SOP!") == normalize("کیا SOP")      # Arabic vs Urdu letters, punctuation
    wer, cer = error_rates(["میں گھر جا رہا ہوں"], ["میں گھر جا رہی ہوں"])
    assert abs(wer - 0.2) < 1e-9 and 0 < cer < 0.2
