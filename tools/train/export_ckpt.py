#!/usr/bin/env python3
"""Turn a generator checkpoint of train.py into a weight file for the Rust
decoder, with PyTorch reference output to verify the port against.

Writes <out>/<name>.nvw and, for the first clips of the validation split,
<out>/<name>-ref/<clip>.mel.f32 and .pcm.f32 (what `vocos verify` reads) and
<clip>.wav, the recording itself.

    .venv/bin/python tools/train/export_ckpt.py runs/s/gen_0400000.pt --data data/val16k --out data/trained --name s
"""
import argparse
import json
import pathlib
import sys
import types

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from export import export_weights  # noqa: E402
from train.train import HOP, SAMPLE_RATE, Generator  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=pathlib.Path)
    ap.add_argument("--data", type=pathlib.Path, required=True, help="directory with val.pcm.npy and friends")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--clips", type=int, default=50)
    args = ap.parse_args()

    torch.set_num_threads(1)
    state = torch.load(args.checkpoint, map_location="cpu")
    cfg = state["cfg"]
    gen = Generator(cfg["dim"], cfg["inter"], cfg["layers"])
    gen.backbone.load_state_dict(state["backbone"])
    gen.head.load_state_dict(state["head"])
    gen.eval()

    args.out.mkdir(parents=True, exist_ok=True)
    model = types.SimpleNamespace(backbone=gen.backbone, head=gen.head, feature_extractor=gen.feature_extractor)
    info = export_weights(model, args.out / f"{args.name}.nvw")
    info.update(step=state["step"], val_mel=state["val_mel"])
    print(json.dumps(info))

    pcm = np.load(args.data / "val.pcm.npy")
    off = np.load(args.data / "val.off.npy")
    peak = np.load(args.data / "val.peak.npy")
    names = json.loads((args.data / "val.json").read_text())
    ref = args.out / f"{args.name}-ref"
    ref.mkdir(exist_ok=True)
    for i in range(min(args.clips, len(names))):
        a, b = int(off[i]), int(off[i + 1])
        b = a + (b - a) // HOP * HOP
        audio = torch.from_numpy(pcm[a:b].astype(np.float32) * (10.0 ** (-3.0 / 20.0) / peak[i]))[None]
        with torch.inference_mode():
            mel = gen.feature_extractor(audio)
            out = gen.head(gen.backbone(mel))
        mel[0].t().contiguous().numpy().astype("<f4").tofile(ref / f"{names[i]}.mel.f32")
        out[0].numpy().astype("<f4").tofile(ref / f"{names[i]}.pcm.f32")
        sf.write(ref / f"{names[i]}.wav", audio[0].numpy(), SAMPLE_RATE, subtype="PCM_16")
    (ref / "manifest.json").write_text(json.dumps(dict(info, utterances=names[: args.clips])))


if __name__ == "__main__":
    main()
