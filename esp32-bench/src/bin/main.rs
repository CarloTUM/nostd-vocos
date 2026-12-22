//! Times the decoder on an ESP32 and prints one `RESULT` line per case on
//! the serial port.
//!
//! The pretrained Vocos has 13.5 million parameters and the chip has 520 KiB
//! of RAM, so this runs models of the same architecture in smaller sizes,
//! with random weights (`tools/synth.py`). Time per frame does not depend on
//! what the weights are. A few output samples are printed as well, to check
//! against the same decode on the host.
//!
//! Each model is linked into flash. The smallest one is also copied into RAM
//! and measured from there, which shows what reading weights through the
//! flash cache costs. A second pass with the decoder's profiler on prints
//! one `PROFILE` line per case: microseconds per section.

#![no_std]
#![no_main]

use core::ptr::addr_of_mut;

use esp_backtrace as _;
use esp_hal::{clock::CpuClock, main, time::Instant};
use esp_println::println;
use nostd_vocos::{Stream, Weights, include_weights, state_len};

esp_bootloader_esp_idf::esp_app_desc!();

static TINY: &[u8] = include_weights!("../../models/tiny.nvw");
static TINY_MEL: &[u8] = include_weights!("../../models/tiny.mel.f32");
static SMALL: &[u8] = include_weights!("../../models/small.nvw");
static SMALL_MEL: &[u8] = include_weights!("../../models/small.mel.f32");

/// Room for a copy of the smallest model's weight file.
const RAM_WORDS: usize = 31 * 1024;
const STATE_WORDS: usize = 12 * 1024;
const PCM_WORDS: usize = 8 * 256;

static mut RAM: [f32; RAM_WORDS] = [0.0; RAM_WORDS];
static mut STATE: [f32; STATE_WORDS] = [0.0; STATE_WORDS];
static mut PCM: [f32; PCM_WORDS] = [0.0; PCM_WORDS];

/// Output samples reported for comparison with the host.
const PROBES: [usize; 8] = [0, 100, 1000, 2000, 3000, 4000, 5000, 6000];

/// Views bytes that `include_weights!` aligned as `f32`.
fn words(bytes: &'static [u8]) -> &'static [f32] {
    assert!((bytes.as_ptr() as usize).is_multiple_of(4) && bytes.len().is_multiple_of(4));
    // SAFETY: aligned and sized as checked, every bit pattern is an f32, and
    // the data is immutable for the life of the program.
    unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) }
}

fn bench(name: &str, place: &str, weights: Weights<'_>, mel: &[f32], chunk: usize, state: &mut [f32], pcm: &mut [f32]) {
    let cfg = *weights.config();
    let need = state_len(&cfg, chunk);
    if need > state.len() || chunk * cfg.hop > pcm.len() {
        println!("SKIP model={} place={} chunk={} state_words={}", name, place, chunk, need);
        return;
    }
    let mut stream = match Stream::new(weights, &mut state[..need], chunk) {
        Ok(s) => s,
        Err(e) => {
            println!("ERROR model={} {}", name, e);
            return;
        }
    };
    let delay = stream.delay_frames();

    let mut micros = [0u32; 128];
    let mut calls = 0;
    let mut probes = [0u32; PROBES.len()];
    let mut samples = 0;
    let start = Instant::now();
    for part in mel.chunks(chunk * cfg.n_mels) {
        let t = Instant::now();
        let n = match stream.push(part, pcm) {
            Ok(n) => n,
            Err(e) => {
                println!("ERROR model={} {}", name, e);
                return;
            }
        };
        if calls < micros.len() {
            micros[calls] = t.elapsed().as_micros() as u32;
            calls += 1;
        }
        for (slot, &at) in probes.iter_mut().zip(&PROBES) {
            if at >= samples && at < samples + n {
                *slot = pcm[at - samples].to_bits();
            }
        }
        samples += n;
    }
    let total = start.elapsed().as_micros() as u32;

    // Until the delay is filled the later stages have nothing to do, so
    // those calls are cheaper and do not count.
    let warm = delay.div_ceil(chunk);
    let steady = &mut micros[warm.min(calls)..calls];
    steady.sort_unstable();
    let (min, med, max) = match steady {
        [] => (0, 0, 0),
        s => (s[0], s[s.len() / 2], s[s.len() - 1]),
    };
    let frames = mel.len() / cfg.n_mels;
    println!(
        "RESULT model={} place={} chunk={} params={} frames={} delay_frames={} state_bytes={} \
         call_us_min={} call_us_med={} call_us_max={} total_us={} samples={} \
         probes={:08x},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x}",
        name,
        place,
        chunk,
        cfg.param_count(),
        frames,
        delay,
        need * 4,
        min,
        med,
        max,
        total,
        samples,
        probes[0],
        probes[1],
        probes[2],
        probes[3],
        probes[4],
        probes[5],
        probes[6],
        probes[7],
    );
}

/// Microseconds since boot, the clock for the decoder's profiler.
fn clock_us() -> u64 {
    Instant::now().duration_since_epoch().as_micros()
}

/// Decodes once more with the profiler on and prints the time per section.
fn profile(name: &str, place: &str, weights: Weights<'_>, mel: &[f32], chunk: usize, state: &mut [f32], pcm: &mut [f32]) {
    let cfg = *weights.config();
    let need = state_len(&cfg, chunk);
    if need > state.len() || chunk * cfg.hop > pcm.len() {
        return;
    }
    let Ok(mut stream) = Stream::new(weights, &mut state[..need], chunk) else {
        return;
    };
    // Fill the delay first, so that every stage is working when the clock starts.
    let warm = stream.delay_frames().next_multiple_of(chunk) * cfg.n_mels;
    let (head, tail) = mel.split_at(warm.min(mel.len()));
    for part in head.chunks(chunk * cfg.n_mels) {
        let _ = stream.push(part, pcm);
    }
    stream.profile_with(clock_us);
    for part in tail.chunks(chunk * cfg.n_mels) {
        let _ = stream.push(part, pcm);
    }
    let t = stream.profile_take();
    println!(
        "PROFILE model={} place={} chunk={} frames={} us_embed={} us_depthwise={} us_pw1={} us_gelu={} \
         us_pw2={} us_head={} us_polar={} us_ifft={} us_ola={}",
        name,
        place,
        chunk,
        tail.len() / cfg.n_mels,
        t[0],
        t[1],
        t[2],
        t[3],
        t[4],
        t[5],
        t[6],
        t[7],
        t[8],
    );
}

#[allow(clippy::large_stack_frames, reason = "the result line has many fields")]
#[main]
fn main() -> ! {
    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let _peripherals = esp_hal::init(config);

    // SAFETY: `main` runs once on one core and nothing else names these statics.
    let (ram, state, pcm) = unsafe { (&mut *addr_of_mut!(RAM), &mut *addr_of_mut!(STATE), &mut *addr_of_mut!(PCM)) };

    println!("BEGIN nostd-vocos esp32 bench");
    loop {
        for (name, file, mel) in [("tiny", TINY, TINY_MEL), ("small", SMALL, SMALL_MEL)] {
            let mel = words(mel);
            let flash = match Weights::from_bytes(file) {
                Ok(w) => w,
                Err(e) => {
                    println!("ERROR model={} {}", name, e);
                    continue;
                }
            };
            for chunk in [1, 2, 4, 8] {
                bench(name, "flash", flash, mel, chunk, state, pcm);
            }
            profile(name, "flash", flash, mel, 1, state, pcm);
            let file = words(file);
            if file.len() <= ram.len() {
                ram[..file.len()].copy_from_slice(file);
                if let Ok(copy) = Weights::from_words(&ram[..file.len()]) {
                    for chunk in [1, 2, 4, 8] {
                        bench(name, "ram", copy, mel, chunk, state, pcm);
                    }
                    profile(name, "ram", copy, mel, 1, state, pcm);
                }
            }
        }
        println!("DONE");
        let pause = Instant::now();
        while pause.elapsed().as_millis() < 5000 {}
    }
}
