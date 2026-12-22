#!/usr/bin/env python3
"""Export pretrained Vocos weights and reference vectors for the Rust port.

Writes
  data/vocos-mel-24khz.nvw        weights, format below
  data/ref/<id>.mel.f32           log-mel input, [T][n_mels] float32 LE
  data/ref/<id>.pcm.f32           PyTorch output, [(T-1)*hop] float32 LE
  data/ref/<id>.act.f32           activations after embed+norm, after each
                                  ConvNeXt block and after the final norm,
                                  [(layers+2)][T][dim] float32 LE (--acts only)
  data/ref/manifest.json

Weight file (.nvw): little-endian, a 64-byte header of sixteen u32 words
followed by float32 tensors with no padding in between.

  word 0  magic "NVOC"        word 4  intermediate dim
  word 1  format version (1)  word 5  number of ConvNeXt layers
  word 2  n_mels              word 6  n_fft
  word 3  dim                 word 7  hop length
  word 8  sample rate         words 9..15 reserved (0)

  embed.weight        [dim][7][n_mels]   (PyTorch is [dim][n_mels][7])
  embed.bias          [dim]
  norm.weight         [dim]
  norm.bias           [dim]
  per layer:
    dwconv.weight     [7][dim]           (PyTorch is [dim][1][7])
    dwconv.bias       [dim]
    norm.weight       [dim]
    norm.bias         [dim]
    pwconv1.weight    [inter][dim]
    pwconv1.bias      [inter]
    pwconv2.weight    [dim][inter]       gamma folded in
    pwconv2.bias      [dim]              gamma folded in
  final_norm.weight   [dim]
  final_norm.bias     [dim]
  head.weight         [n_fft+2][dim]
  head.bias           [n_fft+2]

The layouts are chosen so that every inner product in the decoder reads its
weights front to back.

    .venv/bin/python tools/export.py [--speech data/speech] [--acts]
"""
import argparse
import json
import pathlib
import struct

import numpy as np
import soundfile as sf
import torch
from vocos import Vocos

MAGIC = 0x434F564E  # "NVOC" little-endian
VERSION = 1
REPO = "charactr/vocos-mel-24khz"


def f32(t: torch.Tensor) -> bytes:
    return t.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes()


def export_weights(model: Vocos, path: pathlib.Path) -> dict:
    bb, head = model.backbone, model.head
    n_mels = bb.embed.in_channels
    dim = bb.embed.out_channels
    inter = bb.convnext[0].pwconv1.out_features
    layers = len(bb.convnext)
    n_fft = head.istft.n_fft
    hop = head.istft.hop_length
    sr = model.feature_extractor.mel_spec.sample_rate
    assert bb.embed.kernel_size == (7,) and bb.embed.padding == (3,)
    assert head.istft.padding == "center" and head.istft.win_length == n_fft
    assert not bb.adanorm

    out = bytearray()
    out += struct.pack("<16I", MAGIC, VERSION, n_mels, dim, inter, layers, n_fft, hop, sr, *([0] * 7))
    out += f32(bb.embed.weight.permute(0, 2, 1))
    out += f32(bb.embed.bias)
    out += f32(bb.norm.weight)
    out += f32(bb.norm.bias)
    for blk in bb.convnext:
        assert blk.dwconv.kernel_size == (7,) and blk.dwconv.groups == dim
        gamma = blk.gamma.detach()
        out += f32(blk.dwconv.weight[:, 0, :].t())
        out += f32(blk.dwconv.bias)
        out += f32(blk.norm.weight)
        out += f32(blk.norm.bias)
        out += f32(blk.pwconv1.weight)
        out += f32(blk.pwconv1.bias)
        out += f32(blk.pwconv2.weight * gamma[:, None])
        out += f32(blk.pwconv2.bias * gamma)
    out += f32(bb.final_layer_norm.weight)
    out += f32(bb.final_layer_norm.bias)
    out += f32(head.out.weight)
    out += f32(head.out.bias)
    path.write_bytes(out)

    cfg = dict(n_mels=n_mels, dim=dim, inter=inter, layers=layers, n_fft=n_fft, hop=hop, sample_rate=sr)
    params = (len(out) - 64) // 4
    assert params == sum(p.numel() for p in list(bb.parameters()) + list(head.parameters())) - layers * dim
    return dict(cfg, params=params, bytes=len(out))


@torch.inference_mode()
def activations(model: Vocos, mel: torch.Tensor) -> torch.Tensor:
    bb = model.backbone
    acts = []
    x = bb.embed(mel)
    x = bb.norm(x.transpose(1, 2)).transpose(1, 2)
    acts.append(x.transpose(1, 2)[0])
    for blk in bb.convnext:
        x = blk(x)
        acts.append(x.transpose(1, 2)[0])
    acts.append(bb.final_layer_norm(x.transpose(1, 2))[0])
    return torch.stack(acts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", type=pathlib.Path, default=pathlib.Path("data/speech"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--acts", action="store_true", help="also dump per-layer activations")
    args = ap.parse_args()

    torch.set_num_threads(1)
    model = Vocos.from_pretrained(REPO)
    info = export_weights(model, args.out / "vocos-mel-24khz.nvw")
    print("weights:", info)

    ref = args.out / "ref"
    ref.mkdir(parents=True, exist_ok=True)
    manifest = []
    for wav in sorted(args.speech.glob("*.wav")):
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
        assert sr == info["sample_rate"], (wav, sr)
        x = torch.from_numpy(audio[:, 0])[None]
        with torch.inference_mode():
            mel = model.feature_extractor(x)
            pcm = model.decode(mel)
        frames = mel.shape[2]
        assert pcm.shape[1] == (frames - 1) * info["hop"]
        (ref / f"{wav.stem}.mel.f32").write_bytes(f32(mel[0].t()))
        (ref / f"{wav.stem}.pcm.f32").write_bytes(f32(pcm[0]))
        if args.acts:
            (ref / f"{wav.stem}.act.f32").write_bytes(f32(activations(model, mel)))
        manifest.append(dict(id=wav.stem, frames=frames, samples=pcm.shape[1], seconds=round(pcm.shape[1] / sr, 3)))
        print(f"{wav.stem}: {frames} frames, {pcm.shape[1] / sr:.2f} s")
    (ref / "manifest.json").write_text(json.dumps(dict(model=REPO, **info, utterances=manifest), indent=1) + "\n")


if __name__ == "__main__":
    main()
