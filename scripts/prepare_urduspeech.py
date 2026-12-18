"""Step 3: download part of the UrduSpeech corpus (ASLP-lab, CC-BY-4.0) and build manifests.

UrduSpeech has 89 hours of real Urdu-English code-switched speech (subset US-CS),
which is exactly the kind of speech our agent hears. We use:
  - test.jsonl: up to 400 clips from the manually-checked benchmark set (US-CS).
Training data is downloaded on Kaggle by the notebook, not on this PC.

    python scripts/prepare_urduspeech.py --inspect     # list the folders first
    python scripts/prepare_urduspeech.py               # download the test clips
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import config  # noqa: E402

REPO = "ASLP-lab/UrduSpeech"
OUT = config.DATA_DIR / "urduspeech"


def list_files():
    from huggingface_hub import list_repo_files
    return list_repo_files(REPO, repo_type="dataset")


def build_manifest(root: Path, out: Path, max_items: int | None):
    rows = []
    for tfile in sorted(root.rglob("*_final_transcription.jsonl")):
        for line in tfile.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            wav = tfile.parent / "audio" / r["Audio_Clip"]
            if not wav.suffix:
                wav = wav.with_suffix(".wav")
            if wav.exists() and r.get("Transcription"):
                rows.append({"audio": str(wav.resolve()), "text": r["Transcription"],
                             "seconds": r.get("Duration_seconds")})
    rows = rows[:max_items] if max_items else rows
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")
    print(f"{out}: {len(rows)} clips")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--test-pattern", default="*enchmark*/US-CS/short/*",
                    help="glob for the benchmark code-switched short clips (check with --inspect)")
    args = ap.parse_args()

    files = list_files()
    if args.inspect:
        tops = sorted({"/".join(f.split("/")[:4]) for f in files})
        print(f"{len(files)} files. Folders:\n" + "\n".join(tops[:200]))
        sys.exit()

    from huggingface_hub import snapshot_download
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(snapshot_download(REPO, repo_type="dataset", local_dir=OUT / "raw",
                                  allow_patterns=[args.test_pattern]))
    build_manifest(root, OUT / "test.jsonl", max_items=400)
