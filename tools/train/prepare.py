#!/usr/bin/env python3
"""Turn LJSpeech into the arrays train.py reads.

Every clip is resampled from 22.05 kHz to 16 kHz and stored as 16-bit PCM,
all clips of a split one after another:

  <out>/<split>.pcm.npy    int16, all samples
  <out>/<split>.off.npy    int64, where each clip starts, plus the end
  <out>/<split>.peak.npy   float32, largest absolute sample of each clip
  <out>/<split>.json       clip names

The validation split is chapter LJ050, which training never sees.

    python3 prepare.py LJSpeech-1.1 data16k [--jobs 16]
"""
import argparse
import json
import multiprocessing
import pathlib

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SOURCE_RATE = 22050
UP, DOWN = 320, 441  # 22050 * 320 / 441 = 16000


def load(path: str) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    assert rate == SOURCE_RATE and audio.ndim == 1, (path, rate, audio.shape)
    out = resample_poly(audio, UP, DOWN)
    return np.clip(np.round(out * 32767.0), -32768, 32767).astype(np.int16)


def write(out: pathlib.Path, split: str, files: list, jobs: int) -> None:
    with multiprocessing.Pool(jobs) as pool:
        clips = pool.map(load, [str(f) for f in files], chunksize=32)
    offsets = np.zeros(len(clips) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(c) for c in clips])
    np.save(out / f"{split}.pcm.npy", np.concatenate(clips))
    np.save(out / f"{split}.off.npy", offsets)
    np.save(out / f"{split}.peak.npy", np.array([max(1, int(np.abs(c.astype(np.int32)).max())) for c in clips], dtype=np.float32))
    (out / f"{split}.json").write_text(json.dumps([f.stem for f in files]))
    print(f"{split}: {len(clips)} clips, {offsets[-1] / 16000 / 3600:.2f} h")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    files = sorted((args.source / "wavs").glob("*.wav"))
    assert files, f"no wavs under {args.source}"
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out, "val", [f for f in files if f.stem.startswith("LJ050-")], args.jobs)
    write(args.out, "train", [f for f in files if not f.stem.startswith("LJ050-")], args.jobs)


if __name__ == "__main__":
    main()
