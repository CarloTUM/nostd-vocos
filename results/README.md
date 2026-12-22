# Results

The tables behind the main README. The files they come from are in this folder.

## Lookahead

`lookahead.json`. Pretrained `vocos-mel-24khz`, 24 LibriTTS test-clean utterances. One digit per convolution: the embedding, then blocks 1 to 8.

| lookahead | delay | PESQ | log-mel L1 to recording |
|:---|---:|---:|---:|
| `333333333`, exact | 309 ms | 3.63 | 0.128 |
| `331033333` | 256 ms | 3.57 | 0.132 |
| `330032232` | 213 ms | 3.52 | 0.147 |
| `330021021` | 149 ms | 3.21 | 0.166 |
| `200011011` | 85 ms | 3.16 | 0.200 |
| `100001010` | 53 ms | 2.83 | 0.260 |
| `000000000`, causal | 21 ms | 1.69 | 0.420 |
| `333333300` | 245 ms | 2.32 | 0.294 |
| `033333333` | 277 ms | 2.64 | 0.330 |

The first seven rows follow a greedy search that removes one frame at a time where it hurts least. It was run on 8 of the utterances by log-mel distance and scored on all 24. It empties blocks 2 and 3 first and keeps the embedding and block 1 the longest. The last two rows take the lookahead away from the last two blocks and from the embedding instead, and are much worse at a similar delay.

Neighbouring rows differ by less than the noise, which is about 0.05 PESQ. The paper reports 3.70 for this model on the full test set.

## Laptop

`laptop-x86_64.json`, `torch-stream-x86_64.jsonl`. One core of a Ryzen AI 9 HX 370, 10.9 s of speech, µs per frame.

| frames per call | this crate | PyTorch streaming | ratio | call p99 | decoder state |
|---:|---:|---:|---:|---:|---:|
| 1 | 1226 | 16957 | 13.8x | 1.47 ms | 144 KiB |
| 2 | 818 | 8262 | 10.1x | 2.08 ms | 168 KiB |
| 4 | 493 | 4325 | 8.8x | 2.18 ms | 217 KiB |
| 8 | 426 | 2265 | 5.3x | 3.54 ms | 314 KiB |
| 16 | 335 | 1251 | 3.7x | 5.44 ms | 510 KiB |
| 32 | 281 | 739 | 2.6x | 8.65 ms | 900 KiB |

PyTorch streaming is upstream Vocos (PyTorch 2.5.1 with MKL, same core) decoding each chunk with 29 frames of context on both sides and keeping the middle. A PyTorch version that keeps state per layer would be much closer, but upstream has none. PyTorch on the whole utterance in one call: 242 µs per frame.

87 to 91 % of the time is spent in the two linear layers of each block. That is 50 MB of weights going through the cache once per call, which is why larger chunks are cheaper per frame.

From process start to the finished file for 1.1 s of speech: 0.07 s against 1.03 s. Process memory: 57 MiB against 361 MiB, of which 52 MiB are the weights.

## ESP32, flash

`esp32-wroom32.json`, `esp32-wroom32-dio80.json`, `esp32-wroom32-qio80.json`. ESP32-WROOM-32, 240 MHz. Two models with random weights at 16 kHz, used for timing only:

| model | parameters | weight file | frame |
|:---|---:|---:|---:|
| tiny (40 mel, 32/96 wide, 2 blocks, FFT 256) | 30,818 | 123 KB | 8 ms |
| small (80 mel, 64/192 wide, 4 blocks, FFT 512) | 171,458 | 686 KB | 16 ms |

ms per frame, real-time factor in brackets:

| tiny, weights read from | 1 frame per call | 2 | 4 | 8 |
|:---|---:|---:|---:|---:|
| flash, DIO at 40 MHz (default) | 18.58 (2.32) | 9.86 (1.23) | 5.51 (0.69) | 3.35 (0.42) |
| flash, DIO at 80 MHz | 10.23 (1.28) | 5.64 (0.70) | 3.41 (0.43) | 2.29 (0.29) |
| flash, QIO at 80 MHz | 6.60 (0.83) | 3.81 (0.48) | 2.48 (0.31) | 1.82 (0.23) |
| RAM | 1.44 (0.18) | 1.21 (0.15) | 1.19 (0.15) | 1.17 (0.15) |

| small, weights read from | 1 frame per call | 2 | 4 | 8 |
|:---|---:|---:|---:|---:|
| flash, DIO at 40 MHz (default) | 95.54 (5.97) | 49.78 (3.11) | 27.07 (1.69) | 15.77 (0.99) |
| flash, DIO at 80 MHz | 51.81 (3.24) | 27.73 (1.73) | 16.08 (1.00) | 10.27 (0.64) |
| flash, QIO at 80 MHz | 32.83 (2.05) | 18.14 (1.13) | 11.24 (0.70) | 7.84 (0.49) |

The small model's weights are larger than the chip's RAM, so they are read in place from flash. Decoder state is 9.5 to 20.3 KiB for tiny and 22.5 to 47.4 KiB for small. Eight output samples per run are compared with the same decode on the laptop and agree to 1.6e-6 of the signal peak.

## ESP32, arithmetic

`esp32-v0.json` to `esp32-v4-rfft.json`. The tiny model from RAM, one frame per call, µs per frame:

| | matrix products | GELU | exp, sin, cos | inverse FFT | overlap-add | whole frame |
|:---|---:|---:|---:|---:|---:|---:|
| first version | 1538 | 352 | 198 | 426 | 210 | 2905 |
| four rows per pass through the input | 1131 | 352 | 198 | 426 | 210 | 2499 |
| fused multiply-add (`madd.s`) | 639 | 352 | 198 | 426 | 210 | 2007 |
| no division in GELU and overlap-add | 640 | 225 | 198 | 426 | 116 | 1785 |
| real FFT of half the size, envelope held | 638 | 225 | 197 | 166 | 50 | 1446 |

The columns are from a second run with the profiler on. The depthwise convolutions (57 µs) are left out. The ESP32's FPU has no divide instruction and the software routine costs about 200 cycles. It was being called once per GELU element and once per output sample. The fused multiply-add needs the `nightly` feature of the crate.

## Trained models

`esp32-s-10k.json`. LJSpeech at 16 kHz, chapter LJ050 held out, 80 mel bands, FFT 1024, hop 256. After 10,000 of 300,000 steps, on 20 held-out clips:

| model | parameters | weight file | PESQ | log-mel L1 to recording | this crate against PyTorch |
|:---|---:|---:|---:|---:|---:|
| XS (32/96 wide, 2 blocks) | 65,122 | 261 KB | 1.71 | 0.350 | 110 dB |
| S (64/192 wide, 4 blocks) | 204,738 | 819 KB | 2.34 | 0.255 | 107 dB |
| L (192/576 wide, 6 blocks) | 1,649,730 | 6.6 MB | 2.83 | 0.192 | 104 dB |
| full size (512/1536 wide, 8 blocks) | 13,455,874 | 53.8 MB | 3.06 | 0.160 | 112 dB |

S on the ESP32, weights in flash (QIO at 80 MHz), 8 frames per call: a held-out sentence of 4.29 s decodes in 3.02 s. The slowest call takes 80 ms of the 128 ms of audio it produces.
