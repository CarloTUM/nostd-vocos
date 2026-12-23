//! Tests against the pretrained model and PyTorch reference output.
//!
//! They need `data/vocos-mel-24khz.nvw` and `data/ref/`, which
//! `tools/export.py` writes. Without them the tests say so and pass, so that
//! `cargo test` works on a fresh checkout. The test against the small model
//! in `models/` needs nothing else and always runs.

use std::fs;
use std::path::{Path, PathBuf};

use nostd_vocos::{state_len, Error, Stream, Weights};

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data")
}

fn read_f32(path: &Path) -> Option<Vec<f32>> {
    let bytes = fs::read(path).ok()?;
    Some(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn weights_file() -> Option<Vec<f32>> {
    let words = read_f32(&data().join("vocos-mel-24khz.nvw"));
    if words.is_none() {
        eprintln!("skipped: data/vocos-mel-24khz.nvw is missing, run tools/export.py");
    }
    words
}

/// Mel inputs of the reference utterances, shortest first.
fn utterances() -> Vec<(String, Vec<f32>)> {
    let mut all: Vec<(String, Vec<f32>)> = fs::read_dir(data().join("ref"))
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_suffix(".mel.f32").map(str::to_owned))
        .filter_map(|id| Some((id.clone(), read_f32(&data().join("ref").join(format!("{id}.mel.f32")))?)))
        .collect();
    all.sort_by_key(|(id, mel)| (mel.len(), id.clone()));
    all
}

/// Decodes `mel`, pushing `feed[i % feed.len()]` frames per call.
fn decode(weights: Weights<'_>, mel: &[f32], chunk: usize, feed: &[usize], look: Option<&[u8]>) -> Vec<f32> {
    let cfg = *weights.config();
    let mut state = vec![0.0; state_len(&cfg, chunk)];
    let mut stream = match look {
        Some(l) => Stream::with_lookahead(weights, &mut state, chunk, l).unwrap(),
        None => Stream::new(weights, &mut state, chunk).unwrap(),
    };
    let frames = mel.len() / cfg.n_mels;
    let mut pcm = vec![0.0; frames * cfg.hop + stream.max_finish_samples()];
    let (mut at, mut len, mut call) = (0, 0, 0);
    while at < frames {
        let n = feed[call % feed.len()].min(frames - at);
        len += stream.push(&mel[at * cfg.n_mels..(at + n) * cfg.n_mels], &mut pcm[len..]).unwrap();
        at += n;
        call += 1;
    }
    len += stream.finish(&mut pcm[len..]).unwrap();
    pcm.truncate(len);
    pcm
}

fn snr_db(got: &[f32], want: &[f32]) -> f64 {
    let (mut signal, mut noise) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        signal += (*w as f64).powi(2);
        noise += (*g as f64 - *w as f64).powi(2);
    }
    10.0 * (signal / noise.max(1e-300)).log10()
}

fn bits(pcm: &[f32]) -> Vec<u32> {
    pcm.iter().map(|s| s.to_bits()).collect()
}

#[test]
fn matches_pytorch() {
    let Some(words) = weights_file() else { return };
    let weights = Weights::from_words(&words).unwrap();
    for (id, mel) in utterances().into_iter().take(6) {
        let want = read_f32(&data().join("ref").join(format!("{id}.pcm.f32"))).unwrap();
        let got = decode(weights, &mel, 8, &[8], None);
        assert_eq!(got.len(), want.len(), "{id}: length");
        let snr = snr_db(&got, &want);
        assert!(snr > 80.0, "{id}: SNR against PyTorch is only {snr:.1} dB");
    }
}

/// The XS model from `models/` on one held-out sentence, against what PyTorch
/// decodes from the same mel frames with the same weights.
#[test]
fn small_model_matches_pytorch() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let words = read_f32(&root.join("models/xs.nvw")).unwrap();
    let mel = read_f32(&root.join("tests/data/LJ050-0005.mel.f32")).unwrap();
    let want = read_f32(&root.join("tests/data/LJ050-0005.xs.pcm.f32")).unwrap();
    let weights = Weights::from_words(&words).unwrap();
    let got = decode(weights, &mel, 8, &[8], None);
    assert_eq!(got.len(), want.len());
    let snr = snr_db(&got, &want);
    assert!(snr > 80.0, "SNR against PyTorch is only {snr:.1} dB");
    let one = decode(weights, &mel, 1, &[1], None);
    assert!(bits(&one) == bits(&got), "chunk 1 and chunk 8 differ");
}

/// The output must not depend on the chunk size or on how the frames are
/// split over `push` calls, down to the last bit.
#[test]
fn chunking_does_not_change_a_bit() {
    let Some(words) = weights_file() else { return };
    let weights = Weights::from_words(&words).unwrap();
    let Some((_, mel)) = utterances().into_iter().next() else { return };
    let frames = mel.len() / weights.config().n_mels;
    let whole = bits(&decode(weights, &mel, frames, &[frames], None));
    for (chunk, feed) in
        [(1, &[1usize][..]), (2, &[2]), (3, &[3]), (5, &[5]), (8, &[8]), (32, &[32]), (4, &[1, 7, 2, 13, 4, 29]), (16, &[3, 16, 1, 40, 5])]
    {
        let got = bits(&decode(weights, &mel, chunk, feed, None));
        assert!(got == whole, "chunk {chunk}, feed {feed:?} differs from decoding in one piece");
    }
}

/// `T` frames give `(T - 1) * hop` samples, also for utterances shorter
/// than the model's receptive field.
#[test]
fn short_utterances() {
    let Some(words) = weights_file() else { return };
    let weights = Weights::from_words(&words).unwrap();
    let cfg = *weights.config();
    let Some((_, mel)) = utterances().into_iter().next() else { return };
    for frames in [1, 2, 3, 4, 7, 26, 27, 28, 29, 30, 31] {
        let part = &mel[..frames * cfg.n_mels];
        let one = decode(weights, part, 1, &[1], None);
        assert_eq!(one.len(), (frames - 1) * cfg.hop, "{frames} frames");
        assert!(one.iter().all(|s| s.is_finite()));
        let big = decode(weights, part, 16, &[16], None);
        assert!(bits(&one) == bits(&big), "{frames} frames: chunk 1 and 16 differ");
    }
}

#[test]
fn shorter_lookahead_keeps_the_length_and_cuts_the_delay() {
    let Some(words) = weights_file() else { return };
    let weights = Weights::from_words(&words).unwrap();
    let cfg = *weights.config();
    let Some((_, mel)) = utterances().into_iter().next() else { return };
    let frames = mel.len() / cfg.n_mels;
    let exact = decode(weights, &mel, 8, &[8], None);
    for look in [[0u8; 9], [1; 9], [3, 3, 2, 2, 1, 1, 0, 0, 0]] {
        let got = decode(weights, &mel, 8, &[8], Some(&look));
        assert_eq!(got.len(), (frames - 1) * cfg.hop);
        assert!(got.iter().all(|s| s.is_finite()));
        assert!(bits(&got) != bits(&exact));
        let one = decode(weights, &mel, 1, &[1], Some(&look));
        assert!(bits(&one) == bits(&got), "lookahead {look:?}: chunk 1 and 8 differ");
    }

    let mut state = vec![0.0; state_len(&cfg, 1)];
    assert_eq!(Stream::new(weights, &mut state, 1).unwrap().delay_frames(), 29);
    assert_eq!(Stream::with_lookahead(weights, &mut state, 1, &[0; 9]).unwrap().delay_frames(), 2);
}

#[test]
fn bad_calls_are_errors() {
    let Some(words) = weights_file() else { return };
    let weights = Weights::from_words(&words).unwrap();
    let cfg = *weights.config();
    let mut state = vec![0.0; state_len(&cfg, 4)];
    let mut pcm = vec![0.0; 64 * cfg.hop];

    let n = state.len();
    assert_eq!(Stream::new(weights, &mut state[..n - 1], 4).err(), Some(Error::StateTooSmall));
    assert_eq!(Stream::new(weights, &mut state, 0).err(), Some(Error::BadInput));
    assert_eq!(Stream::with_lookahead(weights, &mut state, 4, &[3; 8]).err(), Some(Error::BadLookahead));
    assert_eq!(Stream::with_lookahead(weights, &mut state, 4, &[4; 9]).err(), Some(Error::BadLookahead));

    let mut stream = Stream::new(weights, &mut state, 4).unwrap();
    assert_eq!(stream.push(&vec![0.0; cfg.n_mels + 1], &mut pcm), Err(Error::BadInput));
    assert_eq!(stream.push(&vec![0.0; 2 * cfg.n_mels], &mut pcm[..cfg.hop]), Err(Error::OutputTooSmall));
    assert_eq!(stream.finish(&mut pcm[..cfg.hop]), Err(Error::OutputTooSmall));
    stream.finish(&mut pcm).unwrap();
    assert_eq!(stream.push(&vec![0.0; cfg.n_mels], &mut pcm), Err(Error::Finished));
    stream.reset();
    stream.push(&vec![0.0; cfg.n_mels], &mut pcm).unwrap();
}

#[test]
fn rejects_broken_weight_files() {
    assert_eq!(Weights::from_words(&[0.0; 4]).err(), Some(Error::TooShort));
    assert_eq!(Weights::from_words(&[0.0; 64]).err(), Some(Error::BadMagic));
    let Some(mut words) = weights_file() else { return };
    words.pop();
    assert_eq!(Weights::from_words(&words).err(), Some(Error::SizeMismatch));
    words[5] = f32::from_bits(17);
    assert_eq!(Weights::from_words(&words).err(), Some(Error::UnsupportedConfig));
    words[1] = f32::from_bits(2);
    assert_eq!(Weights::from_words(&words).err(), Some(Error::UnsupportedVersion));
}
