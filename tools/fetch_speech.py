#!/usr/bin/env python3
"""Fetch a few LibriTTS test-clean utterances (24 kHz) for evaluation.

Uses the Hugging Face datasets-server rows API so that only the requested
utterances are downloaded, not the whole split. Files land in data/speech/.
LibriTTS is CC BY 4.0; the audio is not part of this repository.

    python3 -I tools/fetch_speech.py [--count 24]
"""
import argparse
import json
import pathlib
import re
import sys
import urllib.parse
import urllib.request

DATASET = "mythicinfinity/libritts"
CONFIG = "clean"
SPLIT = "test.clean"
API = "https://datasets-server.huggingface.co/rows"
SAFE_ID = re.compile(r"^[0-9]+(_[0-9]+)+$")


def get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "nostd-vocos-eval"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/speech"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    q = urllib.parse.urlencode(
        {"dataset": DATASET, "config": CONFIG, "split": SPLIT, "offset": 0, "length": 1}
    )
    total = json.loads(get(f"{API}?{q}"))["num_rows_total"]
    step = max(1, total // args.count)

    manifest = []
    for i in range(args.count):
        q = urllib.parse.urlencode(
            {"dataset": DATASET, "config": CONFIG, "split": SPLIT, "offset": i * step, "length": 1}
        )
        row = json.loads(get(f"{API}?{q}"))["rows"][0]["row"]
        uid = str(row["id"])
        if not SAFE_ID.match(uid):
            print(f"skip: unexpected id {uid!r}", file=sys.stderr)
            continue
        src = row["audio"][0]["src"]
        if not src.startswith("https://datasets-server.huggingface.co/"):
            print(f"skip: unexpected audio host for {uid}", file=sys.stderr)
            continue
        dst = args.out / f"{uid}.wav"
        if not dst.exists():
            dst.write_bytes(get(src))
        manifest.append({"id": uid, "speaker": str(row["speaker_id"]), "text": row["text_normalized"]})
        print(f"{i + 1:3d}/{args.count} {uid} {dst.stat().st_size // 1024} KiB")

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
