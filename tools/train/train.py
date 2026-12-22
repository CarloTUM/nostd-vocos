#!/usr/bin/env python3
"""Train a Vocos of any size at 16 kHz with upstream's recipe.

Model, discriminators and losses are the ones in the `vocos` package, and
the step follows `vocos.experiment.VocosExp`: hinge GAN with the multi-period
and multi-resolution discriminators, feature matching, mel loss times 45,
AdamW at 5e-4 with betas (0.8, 0.9), cosine decay, batches of 16 clips of
16384 samples scaled to a random peak between -6 and -1 dB. What differs is
the plumbing: no Lightning, and the audio lives on the GPU as one int16
tensor (see prepare.py), so there is no data loader.

    python3 train.py --data data16k --out runs/s --dim 64 --inter 192 --layers 4 --max-steps 400000
    python3 train.py --data data16k --out /tmp/x --dim 64 --inter 192 --layers 4 --bench 150
"""
import argparse
import json
import math
import pathlib
import time
import wave

import numpy as np
import torch
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
from vocos.feature_extractors import MelSpectrogramFeatures
from vocos.heads import ISTFTHead
from vocos.loss import DiscriminatorLoss, FeatureMatchingLoss, GeneratorLoss, MelSpecReconstructionLoss
from vocos.models import VocosBackbone

SAMPLE_RATE = 16000
N_FFT = 1024
HOP = 256
N_MELS = 80
MEL_COEFF = 45.0
MRD_COEFF = 0.1


class Clips:
    """One split of prepare.py's output, on the training device."""

    def __init__(self, data: pathlib.Path, split: str, device: torch.device):
        self.pcm = torch.from_numpy(np.load(data / f"{split}.pcm.npy")).to(device)
        self.off = torch.from_numpy(np.load(data / f"{split}.off.npy")).to(device)
        self.peak = torch.from_numpy(np.load(data / f"{split}.peak.npy")).to(device)
        self.len = self.off[1:] - self.off[:-1]

    def batch(self, count: int, segment: int, rng: torch.Generator) -> torch.Tensor:
        """Random segments of random clips, each scaled to a random peak."""
        device = self.pcm.device
        usable = (self.len >= segment).nonzero()[:, 0]
        clip = usable[torch.randint(len(usable), (count,), generator=rng, device=device)]
        room = (self.len[clip] - segment + 1).double()
        start = self.off[clip] + (torch.rand(count, generator=rng, device=device, dtype=torch.float64) * room).long()
        audio = self.pcm[start[:, None] + torch.arange(segment, device=device)[None]].float()
        gain_db = -1.0 - 5.0 * torch.rand(count, generator=rng, device=device)
        return audio * (10.0 ** (gain_db / 20.0) / self.peak[clip])[:, None]

    def clip(self, index: int, gain_db: float = -3.0) -> torch.Tensor:
        """A whole clip, cut to full frames, at a fixed peak."""
        a, b = int(self.off[index]), int(self.off[index + 1])
        b = a + (b - a) // HOP * HOP
        return self.pcm[a:b].float() * (10.0 ** (gain_db / 20.0) / self.peak[index])


class Generator(torch.nn.Module):
    def __init__(self, dim: int, inter: int, layers: int):
        super().__init__()
        self.feature_extractor = MelSpectrogramFeatures(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, padding="center")
        self.backbone = VocosBackbone(input_channels=N_MELS, dim=dim, intermediate_dim=inter, num_layers=layers)
        self.head = ISTFTHead(dim=dim, n_fft=N_FFT, hop_length=HOP, padding="center")

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(self.feature_extractor(audio)))


def write_wav(path: pathlib.Path, audio: torch.Tensor) -> None:
    pcm = (audio.clamp(-1.0, 1.0) * 32767.0).round().short().cpu().numpy()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--inter", type=int, required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=400_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--segment", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--val-clips", type=int, default=64)
    ap.add_argument("--stop-at", type=float, default=math.inf, help="unix time after which to save and stop")
    ap.add_argument("--bench", type=int, default=0, help="time this many steps and exit")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = torch.Generator(device=device).manual_seed(args.seed)

    train = Clips(args.data, "train", device)
    val = Clips(args.data, "val", device)

    gen = Generator(args.dim, args.inter, args.layers).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResolutionDiscriminator().to(device)
    disc_loss, gen_loss, fm_loss = DiscriminatorLoss(), GeneratorLoss(), FeatureMatchingLoss()
    mel_loss = MelSpecReconstructionLoss(sample_rate=SAMPLE_RATE, n_mels=N_MELS).to(device)

    disc_params = list(mpd.parameters()) + list(mrd.parameters())
    opt_d = torch.optim.AdamW(disc_params, lr=args.lr, betas=(0.8, 0.9))
    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.9))

    def cosine(step: int) -> float:
        return 0.5 * (1.0 + math.cos(math.pi * min(step, args.max_steps) / args.max_steps))

    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, cosine)
    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, cosine)

    cfg = dict(dim=args.dim, inter=args.inter, layers=args.layers, n_mels=N_MELS, n_fft=N_FFT, hop=HOP, sample_rate=SAMPLE_RATE)
    params = sum(p.numel() for p in gen.parameters())
    step = 0
    args.out.mkdir(parents=True, exist_ok=True)
    last = args.out / "last.pt"
    if last.exists() and not args.bench:
        state = torch.load(last, map_location=device)
        gen.load_state_dict(state["gen"])
        mpd.load_state_dict(state["mpd"])
        mrd.load_state_dict(state["mrd"])
        opt_d.load_state_dict(state["opt_d"])
        opt_g.load_state_dict(state["opt_g"])
        sched_d.load_state_dict(state["sched_d"])
        sched_g.load_state_dict(state["sched_g"])
        rng.set_state(state["rng"].to(device) if hasattr(state["rng"], "to") else state["rng"])
        step = state["step"]
    print(json.dumps(dict(event="start", cfg=cfg, params=params, step=step, max_steps=args.max_steps, device=str(device))), flush=True)

    def train_step() -> dict:
        audio = train.batch(args.batch, args.segment, rng)
        audio_hat = gen(audio)

        # Discriminators first, on the generator's output held fixed.
        fake = audio_hat.detach()
        real_mp, fake_mp, _, _ = mpd(y=audio, y_hat=fake)
        real_mrd, fake_mrd, _, _ = mrd(y=audio, y_hat=fake)
        loss_mp, parts_mp, _ = disc_loss(disc_real_outputs=real_mp, disc_generated_outputs=fake_mp)
        loss_mrd, parts_mrd, _ = disc_loss(disc_real_outputs=real_mrd, disc_generated_outputs=fake_mrd)
        d = loss_mp / len(parts_mp) + MRD_COEFF * loss_mrd / len(parts_mrd)
        opt_d.zero_grad(set_to_none=True)
        d.backward()
        opt_d.step()
        sched_d.step()

        # Then the generator against the updated discriminators.
        _, fake_mp, maps_real_mp, maps_fake_mp = mpd(y=audio, y_hat=audio_hat)
        _, fake_mrd, maps_real_mrd, maps_fake_mrd = mrd(y=audio, y_hat=audio_hat)
        adv_mp, parts_mp = gen_loss(disc_outputs=fake_mp)
        adv_mrd, parts_mrd = gen_loss(disc_outputs=fake_mrd)
        fm_mp = fm_loss(fmap_r=maps_real_mp, fmap_g=maps_fake_mp) / len(maps_real_mp)
        fm_mrd = fm_loss(fmap_r=maps_real_mrd, fmap_g=maps_fake_mrd) / len(maps_real_mrd)
        mel = mel_loss(audio_hat, audio)
        g = adv_mp / len(parts_mp) + MRD_COEFF * adv_mrd / len(parts_mrd) + fm_mp + MRD_COEFF * fm_mrd + MEL_COEFF * mel
        opt_g.zero_grad(set_to_none=True)
        g.backward()
        opt_g.step()
        sched_g.step()
        return dict(d=d.detach(), g=g.detach(), mel=mel.detach())

    if args.bench:
        warm = max(10, args.bench // 5)
        for _ in range(warm):
            train_step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(args.bench):
            train_step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        rate = args.bench / (time.perf_counter() - t)
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        print(json.dumps(dict(event="bench", cfg=cfg, params=params, steps_per_s=round(rate, 2), gpu_gib=round(peak, 2))), flush=True)
        return

    @torch.no_grad()
    def evaluate() -> float:
        gen.eval()
        total = 0.0
        count = min(args.val_clips, len(val.len))
        for i in range(count):
            audio = val.clip(i)[None]
            audio_hat = gen(audio)
            total += mel_loss(audio_hat, audio).item()
            if i < 2:
                write_wav(args.out / "samples" / f"{step:07d}_{i}.wav", audio_hat[0])
                if not (args.out / "samples" / f"reference_{i}.wav").exists():
                    write_wav(args.out / "samples" / f"reference_{i}.wav", audio[0])
        gen.train()
        return total / count

    def save(val_mel: float) -> None:
        g = dict(cfg=cfg, params=params, step=step, val_mel=val_mel, backbone=gen.backbone.state_dict(), head=gen.head.state_dict())
        torch.save(g, args.out / f"gen_{step:07d}.pt")
        full = dict(
            step=step,
            gen=gen.state_dict(),
            mpd=mpd.state_dict(),
            mrd=mrd.state_dict(),
            opt_d=opt_d.state_dict(),
            opt_g=opt_g.state_dict(),
            sched_d=sched_d.state_dict(),
            sched_g=sched_g.state_dict(),
            rng=rng.get_state(),
        )
        torch.save(full, args.out / "last.tmp")
        (args.out / "last.tmp").replace(last)

    (args.out / "samples").mkdir(exist_ok=True)
    log = open(args.out / "log.jsonl", "a")
    window = {}
    began = mark = time.time()
    mark_step = step
    while step < args.max_steps:
        for k, v in train_step().items():
            window[k] = window.get(k, 0.0) + v
        step += 1
        out_of_time = time.time() > args.stop_at
        if step % 200 == 0:
            now = time.time()
            row = dict(step=step, hours=round((now - began) / 3600, 3), steps_per_s=round((step - mark_step) / (now - mark), 2), lr=sched_g.get_last_lr()[0])
            row.update({k: round(float(v) / (step - mark_step), 4) for k, v in window.items()})
            if not all(math.isfinite(v) for v in row.values()):
                raise SystemExit(f"loss is not finite at step {step}: {row}")
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % 2000 == 0:
                print(json.dumps(row), flush=True)
            window, mark, mark_step = {}, now, step
        if step % args.eval_every == 0 or step == args.max_steps or out_of_time:
            val_mel = evaluate()
            save(val_mel)
            row = dict(event="eval", step=step, val_mel=round(val_mel, 4))
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            mark = time.time()
            mark_step = step
            window = {}
        if out_of_time:
            break
    (args.out / "DONE").write_text(json.dumps(dict(step=step, max_steps=args.max_steps)))
    print(json.dumps(dict(event="done", step=step)), flush=True)


if __name__ == "__main__":
    main()
