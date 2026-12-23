#!/usr/bin/env python3
"""Turn a generator checkpoint of train.py into a weight file for the Rust
decoder, with PyTorch reference output to verify the port against.

Writes <out>/<name>.nvw and, for `clips` clips of the validation split after
the first `skip`, <out>/<name>-ref/<clip>.mel.f32 and .pcm.f32 (what
`vocos verify` reads) and <clip>.wav, the recording itself.

    .venv/bin/python tools/train/export_ckpt.py runs/s/gen_0400000.pt --data data/val16k --out data/trained --name s
"""
import argparse
import json
import pathlib
import shutil
import sys
import types

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from export import export_weights  # noqa: E402
from train.train import HOP, SAMPLE_RATE, Generator  # noqa: E402


def export(checkpoint: pathlib.Path, data: pathlib.Path, out: pathlib.Path, name: str, clips: int = 50, skip: int = 0) -> dict:
    torch.set_num_threads(1)
    state = torch.load(checkpoint, map_location="cpu")
    cfg = state["cfg"]
    gen = Generator(cfg["dim"], cfg["inter"], cfg["layers"])
    gen.backbone.load_state_dict(state["backbone"])
    gen.head.load_state_dict(state["head"])
    gen.eval()

    out.mkdir(parents=True, exist_ok=True)
    model = types.SimpleNamespace(backbone=gen.backbone, head=gen.head, feature_extractor=gen.feature_extractor)
    info = export_weights(model, out / f"{name}.nvw")
    info.update(step=state["step"], val_mel=state["val_mel"])

    pcm = np.load(data / "val.pcm.npy")
    off = np.load(data / "val.off.npy")
    peak = np.load(data / "val.peak.npy")
    names = json.loads((data / "val.json").read_text())[skip : skip + clips]
    ref = out / f"{name}-ref"
    shutil.rmtree(ref, ignore_errors=True)
    ref.mkdir()
    for i, clip in enumerate(names, start=skip):
        a, b = int(off[i]), int(off[i + 1])
        b = a + (b - a) // HOP * HOP
        audio = torch.from_numpy(pcm[a:b].astype(np.float32) * (10.0 ** (-3.0 / 20.0) / peak[i]))[None]
        with torch.inference_mode():
            mel = gen.feature_extractor(audio)
            decoded = gen.head(gen.backbone(mel))
        mel[0].t().contiguous().numpy().astype("<f4").tofile(ref / f"{clip}.mel.f32")
        decoded[0].numpy().astype("<f4").tofile(ref / f"{clip}.pcm.f32")
        sf.write(ref / f"{clip}.wav", audio[0].numpy(), SAMPLE_RATE, subtype="PCM_16")
    (ref / "manifest.json").write_text(json.dumps(dict(info, utterances=names)))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=pathlib.Path)
    ap.add_argument("--data", type=pathlib.Path, required=True, help="directory with val.pcm.npy and friends")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--clips", type=int, default=50)
    ap.add_argument("--skip", type=int, default=0)
    args = ap.parse_args()
    print(json.dumps(export(args.checkpoint, args.data, args.out, args.name, args.clips, args.skip)))


if __name__ == "__main__":
    main()
