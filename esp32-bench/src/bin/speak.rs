//! Decodes one utterance on the ESP32 with a trained model and sends the
//! audio back over the serial port, so that what the chip computed can be
//! listened to and compared with the same decode on the host.
//!
//! `tools/esp32_speak.sh` copies a weight file and a mel input to
//! `models/speech.nvw` and `models/speech.mel.f32`, flashes this and turns
//! the log into a WAV file. The weights are read in place from flash.

#![no_std]
#![no_main]

use core::ptr::addr_of_mut;

use esp_backtrace as _;
use esp_hal::{clock::CpuClock, main, time::Instant};
use esp_println::{print, println};
use nostd_vocos::{Stream, Weights, include_weights, state_len};

esp_bootloader_esp_idf::esp_app_desc!();

static MODEL: &[u8] = include_weights!("../../models/speech.nvw");
static MEL: &[u8] = include_weights!("../../models/speech.mel.f32");

/// Frames per call into the decoder.
const CHUNK: usize = 8;
const STATE_WORDS: usize = 20 * 1024;
const PCM_WORDS: usize = 8 * 1024;

static mut STATE: [f32; STATE_WORDS] = [0.0; STATE_WORDS];
static mut PCM: [f32; PCM_WORDS] = [0.0; PCM_WORDS];

/// Views bytes that `include_weights!` aligned as `f32`.
fn words(bytes: &'static [u8]) -> &'static [f32] {
    assert!((bytes.as_ptr() as usize).is_multiple_of(4) && bytes.len().is_multiple_of(4));
    // SAFETY: aligned and sized as checked, every bit pattern is an f32, and
    // the data is immutable for the life of the program.
    unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) }
}

/// Prints samples as 16-bit hex, 32 to a line, each line with the index of
/// its first sample.
fn send(first: usize, pcm: &[f32]) {
    for (i, line) in pcm.chunks(32).enumerate() {
        print!("PCM {} ", first + i * 32);
        for s in line {
            // Rounded to the nearest step like the WAV writer on the host;
            // `as` alone would cut towards zero.
            let v = s.clamp(-1.0, 1.0) * 32767.0;
            print!("{:04x}", (v + if v < 0.0 { -0.5 } else { 0.5 }) as i16 as u16);
        }
        println!();
    }
}

fn speak(state: &mut [f32], pcm: &mut [f32]) -> Result<(), nostd_vocos::Error> {
    let weights = Weights::from_bytes(MODEL)?;
    let cfg = *weights.config();
    let mel = words(MEL);
    let need = state_len(&cfg, CHUNK);
    if need > state.len() {
        println!("ERROR state_words={} available={}", need, state.len());
        return Ok(());
    }
    let mut stream = Stream::new(weights, &mut state[..need], CHUNK)?;
    if stream.max_finish_samples().max(CHUNK * cfg.hop) > pcm.len() {
        println!("ERROR pcm_words={}", stream.max_finish_samples());
        return Ok(());
    }
    println!(
        "INFO params={} frames={} chunk={} hop={} sample_rate={} state_bytes={} delay_frames={}",
        cfg.param_count(),
        mel.len() / cfg.n_mels,
        CHUNK,
        cfg.hop,
        cfg.sample_rate,
        need * 4,
        stream.delay_frames(),
    );

    let (mut sent, mut compute, mut worst) = (0, 0u64, 0u64);
    for part in mel.chunks(CHUNK * cfg.n_mels) {
        let t = Instant::now();
        let n = stream.push(part, pcm)?;
        let us = t.elapsed().as_micros();
        compute += us;
        if part.len() == CHUNK * cfg.n_mels {
            worst = worst.max(us);
        }
        send(sent, &pcm[..n]);
        sent += n;
    }
    let t = Instant::now();
    let n = stream.finish(pcm)?;
    compute += t.elapsed().as_micros();
    send(sent, &pcm[..n]);
    sent += n;
    println!("END samples={} compute_us={} worst_call_us={}", sent, compute, worst);
    Ok(())
}

#[main]
fn main() -> ! {
    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let _peripherals = esp_hal::init(config);

    // SAFETY: `main` runs once on one core and nothing else names these statics.
    let (state, pcm) = unsafe { (&mut *addr_of_mut!(STATE), &mut *addr_of_mut!(PCM)) };

    loop {
        println!("BEGIN nostd-vocos esp32 speak");
        if let Err(e) = speak(state, pcm) {
            println!("ERROR {}", e);
        }
        println!("DONE");
        let pause = Instant::now();
        while pause.elapsed().as_millis() < 5000 {}
    }
}
