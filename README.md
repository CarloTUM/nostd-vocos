# nostd-vocos

Streaming decoder for [Vocos](https://github.com/gemelo-ai/vocos) in `no_std` Rust. No heap, no dependencies besides `libm`. Mel frames go in, PCM comes out, a few frames at a time.

It runs the pretrained `charactr/vocos-mel-24khz` on a laptop and small models of the same architecture on an ESP32.

Decoded on the ESP32: [S](samples/esp32-s.wav) | [XS](samples/esp32-xs.wav) | [recording](samples/LJ050-0005-recording.wav)

## Streaming

Vocos is not causal: it has nine convolutions over time, and each looks three frames ahead. Here every convolution keeps the last six frames of its input and emits a frame once the three after it have arrived. Every frame of every layer is computed once, and audio comes out 29 frames (309 ms at 24 kHz) after its mel frame went in.

This needs no retraining and it is exact. On 24 LibriTTS utterances the stream matches PyTorch's offline output up to float rounding (88 dB SNR in the worst case), whatever the chunk size. That should answer [#26](https://github.com/gemelo-ai/vocos/issues/26) and [#66](https://github.com/gemelo-ai/vocos/issues/66).

Each convolution can also be given less lookahead. That shortens the delay and changes the output:

| delay | PESQ |
|---:|---:|
| 309 ms (exact) | 3.63 |
| 256 ms | 3.57 |
| 149 ms | 3.21 |
| 85 ms | 3.16 |
| 21 ms (causal) | 1.69 |

Where the lookahead is removed matters more than how much of it. The full table is in [results](results/README.md).

## Speed

One core of a Ryzen AI 9 HX 370, ms per frame. A frame is 10.67 ms of audio.

| frames per call | this crate | PyTorch |
|---:|---:|---:|
| 1 | 1.23 | 16.96 |
| 8 | 0.43 | 2.27 |
| 32 | 0.28 | 0.74 |

The PyTorch column is upstream Vocos decoding each chunk together with 29 frames of context on both sides, which is how you get the exact stream out of it today. Decoding a whole utterance in one call PyTorch needs 0.24 ms per frame, so offline it is still a little faster than this crate.

## ESP32

An ESP32-WROOM-32 has 4 MB of flash and 520 KiB of RAM, and the pretrained model is 54 MB. So I trained smaller ones, with the discriminators and losses of the `vocos` package, on LJSpeech at 16 kHz for 300k steps. PESQ is on 50 held-out clips, the real-time factor is measured on the chip.

| | parameters | weights | PESQ | RTF on the ESP32 | |
|:---|---:|---:|---:|---:|:---|
| XS | 65 k | 261 KB | 2.21 | 0.29 | [wav](samples/esp32-xs.wav) |
| S | 205 k | 819 KB | 2.82 | 0.70 | [wav](samples/esp32-s.wav) |
| L | 1.6 M | 6.6 MB | 3.43 | | [wav](samples/laptop-l.wav) |
| full size | 13.5 M | 54 MB | 3.63 | | [wav](samples/laptop-full.wav) |

XS and S fit. The weights are read directly from flash and the decoder needs 62 and 73 KiB of RAM. What the chip sends back differs from the laptop's output in 1 % of the samples, by one 16-bit step. Both models are in `models/`.

XS got worse after 130k steps, so the one here is that checkpoint. The others are the last.

Flash mode and chunk size matter more than anything in the arithmetic. A model of the size of S is 12 times slower with the default flash settings and one frame per call. Measurements are in [results](results/README.md).

## Usage

```rust
use nostd_vocos::{state_len, Stream, Weights};

let weights = Weights::from_words(file)?;       // &[f32], from flash or a file
let cfg = *weights.config();

const CHUNK: usize = 8;                         // most frames per push
let mut state = vec![0.0; state_len(&cfg, CHUNK)];
let mut stream = Stream::new(weights, &mut state, CHUNK)?;

let mut pcm = vec![0.0; stream.max_finish_samples().max(CHUNK * cfg.hop)];
for frames in mel.chunks(CHUNK * cfg.n_mels) {
    let n = stream.push(frames, &mut pcm)?;     // samples that became final
    play(&pcm[..n]);
}
let n = stream.finish(&mut pcm)?;
play(&pcm[..n]);
```

`state_len` is a `const fn`, so firmware can size a static array with it. `Stream::with_lookahead` sets the lookahead per convolution.

## Reproducing

```sh
cargo run --release -p vocos-cli -- decode models/s.nvw tests/data/LJ050-0005.mel.f32 out.wav
```

decodes a sentence with one of the small models. For the pretrained model and the comparison with PyTorch:

```sh
uv venv --python 3.12 .venv
uv pip install -p .venv -r tools/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

python3 -I tools/fetch_speech.py      # 24 LibriTTS utterances
.venv/bin/python tools/export.py      # pretrained weights and PyTorch reference output
cargo test --release --features std
cargo run --release -p vocos-cli -- verify data/vocos-mel-24khz.nvw data/ref
```

The benchmarks are `tools/bench.py`, `tools/bench_torch_stream.py`, `tools/lookahead.py` and `tools/esp32.sh`. Training is in `tools/train/`.

`tools/esp32_speak.sh models/s.nvw tests/data/LJ050-0005.mel.f32 esp32-s` flashes the board, lets it decode the sentence and writes what comes back to `samples/esp32-s.wav`. The firmware needs the esp Rust toolchain (`espup install`) and `espflash`.

## Limitations

- Weights are `f32`. 8-bit weights are the obvious next step.
- The trained models have one speaker.
- The NEON path compiles but has not run on hardware.
- The lookahead table is from 24 utterances, without any fine-tuning.

## Acknowledgements

The model, the pretrained weights and the training losses are from [Vocos](https://github.com/gemelo-ai/vocos) by Hubert Siuzdak. Speech is from LibriTTS and LJSpeech.

## License

MIT
