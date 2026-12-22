//! `vocos`: decode mel spectrograms, check the decoder against PyTorch
//! reference output, and measure it.

use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use std::{env, fs, io};

use nostd_vocos::{state_len, Config, Stream, Weights};

const USAGE: &str = "\
usage:
  vocos info   <weights.nvw>
  vocos decode <weights.nvw> <in.mel.f32> <out.wav> [--chunk N] [--lookahead L]
  vocos verify <weights.nvw> <ref-dir> [--chunk N]
  vocos bench  <weights.nvw> <in.mel.f32> [--chunk N] [--runs K] [--lookahead L] [--json] [--profile]

  --chunk N       frames per call into the decoder (default 8)
  --lookahead L   'exact' (default), or one digit 0..3 per stage, e.g. 331033333
  --runs K        repetitions, the fastest counts (default 5)
  --profile       time per section of the decoder (build with --features profile)

Mel input is raw little-endian float32, [frames][n_mels]. `decode` writes
16-bit WAV, or raw float32 if the output name ends in .f32.";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Reads a file of little-endian `f32` straight into its final buffer, so
/// that a 54 MB weight file costs 54 MB and not twice that.
fn read_f32(path: &Path) -> io::Result<Vec<f32>> {
    let mut file = fs::File::open(path)?;
    let len = file.metadata()?.len() as usize;
    if !len.is_multiple_of(4) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "length is not a multiple of 4"));
    }
    let mut words = vec![0.0f32; len / 4];
    // SAFETY: the buffer is `len` initialised bytes, u8 has no alignment
    // requirement, and every byte pattern is a valid f32.
    let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), len) };
    file.read_exact(bytes)?;
    if cfg!(target_endian = "big") {
        for w in &mut words {
            *w = f32::from_bits(w.to_bits().swap_bytes());
        }
    }
    Ok(words)
}

fn write_wav(path: &Path, pcm: &[f32], sample_rate: u32) -> io::Result<()> {
    let data_len = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in pcm {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, out)
}

/// Per-stage lookahead from the command line.
fn parse_lookahead(arg: Option<&str>, cfg: &Config) -> Result<Vec<u8>> {
    match arg {
        None | Some("exact") => Ok(vec![3; cfg.stages()]),
        Some(s) => {
            let v: Vec<u8> = s.bytes().map(|b| b.wrapping_sub(b'0')).collect();
            if v.len() != cfg.stages() || v.iter().any(|&r| r > 3) {
                return Err(format!("--lookahead needs {} digits in 0..3", cfg.stages()).into());
            }
            Ok(v)
        }
    }
}

struct Run {
    pcm: Vec<f32>,
    /// Seconds each call took, `push` calls first, `finish` last.
    calls: Vec<f64>,
    /// Seconds from the first call until the first sample came back.
    first_audio: f64,
    delay_frames: usize,
    /// Nanoseconds per decoder section.
    #[cfg(feature = "profile")]
    sections: Vec<u64>,
}

/// Decodes one utterance, `chunk` frames per call.
fn run(weights: Weights<'_>, mel: &[f32], chunk: usize, lookahead: &[u8]) -> Result<Run> {
    let cfg = *weights.config();
    if !mel.len().is_multiple_of(cfg.n_mels) {
        return Err("mel input is not a whole number of frames".into());
    }
    let frames = mel.len() / cfg.n_mels;
    let mut state = vec![0.0f32; state_len(&cfg, chunk)];
    let mut stream = Stream::with_lookahead(weights, &mut state, chunk, lookahead)?;
    #[cfg(feature = "profile")]
    stream.profile_with(clock_ns);
    let mut pcm = vec![0.0f32; frames * cfg.hop + stream.max_finish_samples()];
    let mut calls = Vec::with_capacity(frames / chunk + 2);
    let mut first_audio = None;
    let mut len = 0;
    let start = Instant::now();
    for part in mel.chunks(chunk * cfg.n_mels) {
        let t = Instant::now();
        len += stream.push(part, &mut pcm[len..])?;
        calls.push(t.elapsed().as_secs_f64());
        if len > 0 && first_audio.is_none() {
            first_audio = Some(start.elapsed().as_secs_f64());
        }
    }
    let t = Instant::now();
    len += stream.finish(&mut pcm[len..])?;
    calls.push(t.elapsed().as_secs_f64());
    let delay_frames = stream.delay_frames();
    #[cfg(feature = "profile")]
    let sections = stream.profile_take().to_vec();
    pcm.truncate(len);
    Ok(Run {
        pcm,
        calls,
        first_audio: first_audio.unwrap_or_else(|| start.elapsed().as_secs_f64()),
        delay_frames,
        #[cfg(feature = "profile")]
        sections,
    })
}

/// Peak resident set size of this process in KiB, where the OS tells.
fn peak_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

struct Args {
    positional: Vec<String>,
    chunk: usize,
    runs: usize,
    lookahead: Option<String>,
    json: bool,
    profile: bool,
}

fn parse_args() -> Result<Args> {
    let mut args = Args { positional: Vec::new(), chunk: 8, runs: 5, lookahead: None, json: false, profile: false };
    let mut it = env::args().skip(1);
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--chunk" => args.chunk = value("--chunk")?.parse()?,
            "--runs" => args.runs = value("--runs")?.parse()?,
            "--lookahead" => args.lookahead = Some(value("--lookahead")?),
            "--json" => args.json = true,
            "--profile" => args.profile = true,
            _ if a.starts_with("--") => return Err(format!("unknown option {a}").into()),
            _ => args.positional.push(a),
        }
    }
    if args.chunk == 0 || args.runs == 0 {
        return Err("--chunk and --runs must be at least 1".into());
    }
    Ok(args)
}

fn cmd_info(words: &[f32]) -> Result<()> {
    let weights = Weights::from_words(words)?;
    let c = weights.config();
    println!("mel bins     {}", c.n_mels);
    println!("dim          {}", c.dim);
    println!("intermediate {}", c.inter);
    println!("layers       {}", c.layers);
    println!("n_fft / hop  {} / {}", c.n_fft, c.hop);
    println!("sample rate  {} Hz", c.sample_rate);
    println!("parameters   {}", c.param_count());
    println!("frame rate   {:.2} Hz", c.sample_rate as f64 / c.hop as f64);
    for chunk in [1, 4, 8, 16, 32] {
        println!("state, chunk {:2}  {:.1} KiB", chunk, state_len(c, chunk) as f64 * 4.0 / 1024.0);
    }
    Ok(())
}

fn cmd_decode(words: &[f32], args: &Args) -> Result<()> {
    let weights = Weights::from_words(words)?;
    let cfg = *weights.config();
    let mel = read_f32(Path::new(&args.positional[2]))?;
    let look = parse_lookahead(args.lookahead.as_deref(), &cfg)?;
    let r = run(weights, &mel, args.chunk, &look)?;
    let out = Path::new(&args.positional[3]);
    if out.extension().is_some_and(|e| e == "f32") {
        fs::write(out, r.pcm.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>())?;
    } else {
        write_wav(out, &r.pcm, cfg.sample_rate)?;
    }
    let secs = r.pcm.len() as f64 / cfg.sample_rate as f64;
    let spent: f64 = r.calls.iter().sum();
    println!(
        "{:.2} s of audio in {:.1} ms, RTF {:.4}, delay {} frames ({:.0} ms)",
        secs,
        spent * 1e3,
        spent / secs,
        r.delay_frames,
        r.delay_frames as f64 * cfg.hop as f64 / cfg.sample_rate as f64 * 1e3
    );
    Ok(())
}

fn cmd_verify(words: &[f32], args: &Args) -> Result<ExitCode> {
    let weights = Weights::from_words(words)?;
    let cfg = *weights.config();
    let look = vec![3u8; cfg.stages()];
    let dir = PathBuf::from(&args.positional[2]);
    let mut ids: Vec<String> = fs::read_dir(&dir)?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_suffix(".mel.f32").map(str::to_owned))
        .collect();
    ids.sort();
    if ids.is_empty() {
        return Err(format!("no *.mel.f32 in {}", dir.display()).into());
    }
    println!("{:<28} {:>7} {:>9} {:>11} {:>9}", "utterance", "frames", "samples", "max |err|", "SNR dB");
    let mut worst = f64::INFINITY;
    let mut ok = true;
    for id in &ids {
        let mel = read_f32(&dir.join(format!("{id}.mel.f32")))?;
        let want = read_f32(&dir.join(format!("{id}.pcm.f32")))?;
        let got = run(weights, &mel, args.chunk, &look)?.pcm;
        if got.len() != want.len() {
            println!("{id:<28} length {} != reference {}", got.len(), want.len());
            ok = false;
            continue;
        }
        let (mut signal, mut noise, mut max_err) = (0.0f64, 0.0f64, 0.0f64);
        for (g, w) in got.iter().zip(&want) {
            let e = (*g as f64 - *w as f64).abs();
            signal += (*w as f64).powi(2);
            noise += e * e;
            max_err = max_err.max(e);
        }
        let snr = 10.0 * (signal / noise.max(1e-300)).log10();
        worst = worst.min(snr);
        println!("{:<28} {:>7} {:>9} {:>11.2e} {:>9.1}", id, mel.len() / cfg.n_mels, got.len(), max_err, snr);
    }
    println!("{} utterances, chunk {}, worst SNR against PyTorch {:.1} dB", ids.len(), args.chunk, worst);
    Ok(if ok && worst > 60.0 { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

fn cmd_bench(words: &[f32], args: &Args) -> Result<()> {
    let weights = Weights::from_words(words)?;
    let cfg = *weights.config();
    let mel = read_f32(Path::new(&args.positional[2]))?;
    let look = parse_lookahead(args.lookahead.as_deref(), &cfg)?;
    let frames = mel.len() / cfg.n_mels;
    if args.profile {
        return profile(weights, &mel, args, &look);
    }

    let mut best: Option<Run> = None;
    let mut totals = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        let r = run(weights, &mel, args.chunk, &look)?;
        let total: f64 = r.calls.iter().sum();
        totals.push(total);
        if best.as_ref().is_none_or(|b| total < b.calls.iter().sum()) {
            best = Some(r);
        }
    }
    let best = best.expect("runs >= 1");
    let total: f64 = best.calls.iter().sum();
    let audio = best.pcm.len() as f64 / cfg.sample_rate as f64;
    // Steady-state calls only: the last push may be short and finish drains.
    let full = frames / args.chunk;
    let mut steady: Vec<f64> = best.calls[..full.min(best.calls.len())].to_vec();
    steady.sort_by(f64::total_cmp);
    totals.sort_by(f64::total_cmp);
    let chunk_audio = args.chunk as f64 * cfg.hop as f64 / cfg.sample_rate as f64;

    if args.json {
        let mut s = String::new();
        write!(
            s,
            "{{\"chunk\":{},\"frames\":{},\"audio_s\":{:.4},\"total_ms\":{:.3},\"rtf\":{:.5},\
             \"rtf_median\":{:.5},\"ms_per_frame\":{:.4},\"call_p50_ms\":{:.4},\"call_p99_ms\":{:.4},\
             \"call_max_ms\":{:.4},\"first_audio_ms\":{:.3},\"delay_frames\":{},\"state_kib\":{:.1},\
             \"peak_rss_kib\":{}}}",
            args.chunk,
            frames,
            audio,
            total * 1e3,
            total / audio,
            percentile(&totals, 0.5) / audio,
            total * 1e3 / frames as f64,
            percentile(&steady, 0.5) * 1e3,
            percentile(&steady, 0.99) * 1e3,
            steady.last().copied().unwrap_or(0.0) * 1e3,
            best.first_audio * 1e3,
            best.delay_frames,
            state_len(&cfg, args.chunk) as f64 * 4.0 / 1024.0,
            peak_rss_kib().unwrap_or(0),
        )?;
        println!("{s}");
        return Ok(());
    }

    println!("audio            {:.2} s, {} frames, chunk {} ({:.1} ms of audio per call)", audio, frames, args.chunk, chunk_audio * 1e3);
    println!("total            {:.1} ms, fastest of {} runs (median {:.1} ms)", total * 1e3, args.runs, percentile(&totals, 0.5) * 1e3);
    println!("real-time factor {:.4}  ({:.1}x faster than real time)", total / audio, audio / total);
    println!("per frame        {:.1} us", total * 1e6 / frames as f64);
    println!(
        "per call         p50 {:.3} ms, p99 {:.3} ms, max {:.3} ms",
        percentile(&steady, 0.5) * 1e3,
        percentile(&steady, 0.99) * 1e3,
        steady.last().copied().unwrap_or(0.0) * 1e3
    );
    println!(
        "first audio      after {:.2} ms of compute; algorithmic delay {} frames ({:.0} ms)",
        best.first_audio * 1e3,
        best.delay_frames,
        best.delay_frames as f64 * cfg.hop as f64 / cfg.sample_rate as f64 * 1e3
    );
    println!("decoder state    {:.1} KiB", state_len(&cfg, args.chunk) as f64 * 4.0 / 1024.0);
    if let Some(rss) = peak_rss_kib() {
        println!(
            "peak RSS         {:.1} MiB (weights are read into memory, {:.1} MiB)",
            rss as f64 / 1024.0,
            words.len() as f64 * 4.0 / 1048576.0
        );
    }
    Ok(())
}

/// Monotonic nanoseconds, the clock the profiled stream runs on.
#[cfg(feature = "profile")]
fn clock_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[cfg(feature = "profile")]
fn profile(weights: Weights<'_>, mel: &[f32], args: &Args, look: &[u8]) -> Result<()> {
    let frames = (mel.len() / weights.config().n_mels * args.runs) as f64;
    run(weights, mel, args.chunk, look)?; // warm-up
    let mut nanos = vec![0u64; nostd_vocos::PROFILE_SECTIONS.len()];
    for _ in 0..args.runs {
        for (sum, n) in nanos.iter_mut().zip(run(weights, mel, args.chunk, look)?.sections) {
            *sum += n;
        }
    }
    let total: u64 = nanos.iter().sum();
    println!("chunk {}, {} runs, mean per frame", args.chunk, args.runs);
    for (name, nanos) in nostd_vocos::PROFILE_SECTIONS.iter().zip(nanos) {
        println!("{:<36} {:>8.1} us {:>6.1} %", name, nanos as f64 / frames / 1e3, nanos as f64 * 100.0 / total as f64);
    }
    println!("{:<36} {:>8.1} us", "sum", total as f64 / frames / 1e3);
    Ok(())
}

#[cfg(not(feature = "profile"))]
fn profile(_: Weights<'_>, _: &[f32], _: &Args, _: &[u8]) -> Result<()> {
    Err("--profile needs a build with `--features profile`".into())
}

fn real_main() -> Result<ExitCode> {
    let args = parse_args()?;
    let need = |n: usize| -> Result<()> {
        if args.positional.len() == n {
            Ok(())
        } else {
            Err(USAGE.into())
        }
    };
    let Some(cmd) = args.positional.first().map(String::as_str) else {
        return Err(USAGE.into());
    };
    if args.positional.len() < 2 {
        return Err(USAGE.into());
    }
    let words = read_f32(Path::new(&args.positional[1])).map_err(|e| format!("{}: {e}", args.positional[1]))?;
    match cmd {
        "info" => need(2).and_then(|()| cmd_info(&words))?,
        "decode" => need(4).and_then(|()| cmd_decode(&words, &args))?,
        "verify" => {
            need(3)?;
            return cmd_verify(&words, &args);
        }
        "bench" => need(3).and_then(|()| cmd_bench(&words, &args))?,
        _ => return Err(USAGE.into()),
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match real_main() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
