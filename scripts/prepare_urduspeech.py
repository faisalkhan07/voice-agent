"""Step 3: download part of the UrduSpeech corpus (ASLP-lab, CC-BY-4.0) and build a test manifest.

UrduSpeech has real Urdu-English code-switched speech (subset US-CS), which is exactly the
kind of speech our agent hears. We use a random sample of the short clips (1.5 to 10 s) from
its benchmark set, whose transcripts were checked by native speakers. English words in those
transcripts are written in Latin letters ("بہت rare ہوتا ہے").
Training data is downloaded on Kaggle by the notebook, not on this PC.

    python scripts/prepare_urduspeech.py --inspect     # list the folders first
    python scripts/prepare_urduspeech.py               # download 400 random test clips
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import config  # noqa: E402

REPO = "ASLP-lab/UrduSpeech"
SUBSET = "benchmark/US-benchmark-CS/short"
OUT = config.DATA_DIR / "urduspeech"


def read_transcripts(root: Path) -> list[dict]:
    rows = []
    for tfile in sorted((root / SUBSET).rglob("clean_transcription.jsonl")):
        for line in tfile.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("Audio_Clip") and r.get("Transcription"):
                folder = tfile.parent.relative_to(root).as_posix()
                rows.append({"repo_path": f"{folder}/audio/{r['Audio_Clip']}", "text": r["Transcription"],
                             "seconds": float(r["Duration_seconds"]), "category": tfile.parent.name})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--clips", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from huggingface_hub import list_repo_files, snapshot_download
    files = list_repo_files(REPO, repo_type="dataset")
    if args.inspect:
        tops = sorted({"/".join(f.split("/")[:4]) for f in files})
        print(f"{len(files)} files. Folders:\n" + "\n".join(tops[:200]))
        sys.exit()

    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "raw"
    snapshot_download(REPO, repo_type="dataset", local_dir=raw,
                      allow_patterns=[f"{SUBSET}/*/clean_transcription.jsonl"])
    # The transcripts say .wav where some files are .WAV, so match names ignoring case.
    real_name = {f.lower(): f for f in files if f.startswith(SUBSET)}
    rows = [r for r in read_transcripts(raw) if r["repo_path"].lower() in real_name]
    # Files are sorted by category, so the first N would be nearly all comedy and drama. Shuffle first.
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.clips]
    for r in rows:
        r["repo_path"] = real_name[r["repo_path"].lower()]
    snapshot_download(REPO, repo_type="dataset", local_dir=raw, allow_patterns=[r["repo_path"] for r in rows])
    for r in rows:
        r["audio"] = str((raw / r.pop("repo_path")).resolve())
    rows = [r for r in rows if Path(r["audio"]).exists()]
    out = OUT / "test.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")
    print(f"{out}: {len(rows)} clips, {sum(r['seconds'] for r in rows) / 60:.1f} minutes")
