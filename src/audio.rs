//! Audio file boundaries, optional tempo changes and speaker reference preparation.
//! The reference project performs this processing on the host before the
//! first codec upload. All model operations remain on the GPU.
use anyhow::{ensure, Context, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::{f32::consts::PI, io::Cursor, path::Path};

pub const RATE: usize = 48_000;

/// API-compatible libsndfile PCM_16 conversion. Round to signed Q31 with
/// ties to even before discarding the low half, including for negative samples.
pub fn wav(samples: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        !samples.is_empty() && samples.len() <= ((u32::MAX - 36) / 2) as usize,
        "invalid WAV length"
    );
    let start =
        (std::env::var("IRO_STAGE_PROFILE").as_deref() == Ok("1")).then(std::time::Instant::now);
    let mut buf = Vec::with_capacity(44 + 2 * samples.len());
    let spec = WavSpec {
        channels: 1,
        sample_rate: RATE as u32,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::new(Cursor::new(&mut buf), spec)?;
    for &v in samples {
        ensure!(v.is_finite(), "nonfinite PCM");
        // The saturating Rust cast clamps ±1.0 and any larger finite peaks.
        let q31 = (v * 2147483648.).round_ties_even() as i32;
        writer.write_sample((q31 >> 16) as i16)?;
    }
    writer.finalize()?;
    if let Some(t) = start {
        eprintln!("wav_encode_ms={:.4}", t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(buf)
}

fn decode_wav(path: &Path) -> Result<(Vec<f32>, usize)> {
    let mut reader =
        WavReader::open(path).with_context(|| format!("read reference WAV {}", path.display()))?;
    let spec = reader.spec();
    let rate = spec.sample_rate as usize;
    let channels = usize::from(spec.channels);
    ensure!(
        (1..=768000).contains(&rate) && channels > 0,
        "invalid sample rate or channels"
    );
    let frames = (reader.duration() as usize).min(rate * 120);
    ensure!(frames > 0, "empty reference WAV");
    let mut mono = Vec::new();
    let mut push = |i: usize, sample: f32| -> Result<()> {
        ensure!(sample.is_finite(), "nonfinite reference sample");
        if i.is_multiple_of(channels) {
            mono.push(0.);
        }
        mono[i / channels] += sample;
        Ok(())
    };
    match spec.sample_format {
        SampleFormat::Int => {
            ensure!(
                matches!(spec.bits_per_sample, 8 | 16 | 24 | 32),
                "unsupported PCM format"
            );
            let scale = 1. / (1u32 << (spec.bits_per_sample - 1)) as f32;
            for (i, x) in reader.samples::<i32>().take(frames * channels).enumerate() {
                push(i, x? as f32 * scale)?;
            }
        }
        SampleFormat::Float => {
            for (i, x) in reader.samples::<f32>().take(frames * channels).enumerate() {
                push(i, x?)?;
            }
        }
    }
    ensure!(mono.len() == frames, "truncated reference");
    for x in &mut mono {
        *x /= channels as f32;
    }
    Ok((mono, rate))
}

fn decode_compressed(path: &Path) -> Result<(Vec<f32>, usize)> {
    use symphonia::core::{
        audio::SampleBuffer, errors::Error, formats::FormatOptions, io::MediaSourceStream,
        probe::Hint,
    };
    let mut hint = Hint::new();
    if let Some(s) = path.extension().and_then(|v| v.to_str()) {
        hint.with_extension(s);
    }
    let source = MediaSourceStream::new(Box::new(std::fs::File::open(path)?), Default::default());
    let opts = FormatOptions {
        enable_gapless: true,
        ..Default::default()
    };
    let mut format = symphonia::default::get_probe()
        .format(&hint, source, &opts, &Default::default())?
        .format;
    let track = format.default_track().context("No default audio track")?;
    let id = track.id;
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &Default::default())?;
    let mut mono = Vec::new();
    let mut rate = 0;
    let mut scratch: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != id {
            continue;
        }
        let decoded = decoder.decode(&packet)?;
        let spec = *decoded.spec();
        let ch = spec.channels.count();
        ensure!(
            ch > 0
                && (1..=768000).contains(&spec.rate)
                && (rate == 0 || rate == spec.rate as usize),
            "Invalid or changing audio sample rate"
        );
        rate = spec.rate as usize;
        if decoded.frames() == 0 {
            continue;
        }
        if scratch
            .as_ref()
            .is_none_or(|s| s.capacity() < decoded.frames() * ch)
        {
            scratch = Some(SampleBuffer::new(decoded.capacity() as u64, spec));
        }
        let buffer = scratch.as_mut().unwrap();
        buffer.copy_interleaved_ref(decoded);
        for frame in buffer.samples().chunks_exact(ch) {
            let v = frame.iter().sum::<f32>() / ch as f32;
            ensure!(v.is_finite(), "Nonfinite reference");
            mono.push(v);
            if mono.len() == rate * 120 {
                return Ok((mono, rate));
            }
        }
    }
    ensure!(!mono.is_empty(), "Empty audio track");
    Ok((mono, rate))
}

pub fn load_reference(path: &Path, normalize_db: Option<f32>) -> Result<Vec<f32>> {
    prepare_reference(path, normalize_db, true, 120.)
}
pub fn prepare_reference(
    path: &Path,
    normalize_db: Option<f32>,
    ensure_max: bool,
    seconds: f64,
) -> Result<Vec<f32>> {
    prepare_reference_filtered(
        path,
        normalize_db,
        ensure_max,
        seconds,
        ReferenceFilter::Separate,
    )
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ReferenceFilter {
    Separate,
    Fused,
    Ada,
}
pub(crate) fn prepare_reference_filtered(
    path: &Path,
    normalize_db: Option<f32>,
    ensure_max: bool,
    seconds: f64,
    filter: ReferenceFilter,
) -> Result<Vec<f32>> {
    let (mut mono, rate) = if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
    {
        decode_wav(path)?
    } else {
        decode_compressed(path).with_context(|| format!("decode {}", path.display()))?
    };
    mono.truncate(((seconds * rate as f64) as usize).max(1));
    let mut x = if rate == RATE {
        mono
    } else {
        resample(&mono, rate)
    };
    if let Some(db) = normalize_db {
        ensure!(db.is_finite(), "invalid target loudness");
        let gain = ((db - integrated_lufs(&x, filter)) * (std::f32::consts::LN_10 / 20.)).exp();
        for v in &mut x {
            *v *= gain;
        }
    }
    ensure!(x.iter().all(|v| v.is_finite()), "nonfinite processed audio");
    if normalize_db.is_none() && !ensure_max {
        return Ok(x);
    }
    let peak = x.iter().fold(1f32, |p, v| p.max(v.abs()));
    let gain = peak.recip();
    for v in &mut x {
        *v *= gain;
    }
    Ok(x)
}

/// Post-inference tempo processing. The reference uses FFmpeg atempo. This
/// native WSOLA implementation uses the same speed range and two-stage
/// decomposition but a different alignment search, so samples may differ.
pub fn tempo(mut x: Vec<f32>, speed: f64) -> Result<Vec<f32>> {
    ensure!(
        (0.25..=4.).contains(&speed),
        "Expected speed between 0.25 and 4"
    );
    if speed == 1. {
        return Ok(x);
    }
    ensure!(x.len() >= 128, "Audio too short for tempo conversion");
    let target = (x.len() as f64 / speed).round() as usize;
    if !(0.5..=2.).contains(&speed) {
        let intermediate = (x.len() as f64 / speed.sqrt()).round() as usize;
        x = wsola(&x, intermediate);
    }
    Ok(wsola(&x, target))
}

/// Select one contiguous source grain per output hop by normalized
/// cross-correlation. The search center is the absolute source time, so a
/// series of similarly pitched syllables cannot accumulate alignment drift.
fn wsola(x: &[f32], n: usize) -> Vec<f32> {
    let hop = 1024.min(n / 4).min(x.len() / 4);
    let width = 2 * hop;
    let ramp: Vec<_> = (0..hop)
        .map(|i| 0.5 - 0.5 * (PI * i as f32 / hop as f32).cos())
        .collect();
    let mut y = Vec::with_capacity(n + hop);
    y.extend_from_slice(&x[..width]);
    let last = x.len() - width;
    while y.len() < n {
        let pos = y.len() - hop;
        let center = (pos * last / (n - width)).min(last);
        let begin = center.saturating_sub(hop / 2);
        let end = (center + hop / 2).min(last);
        let overlap = &y[pos..];
        let score = |offset: usize, stride: usize| {
            let mut dot = 0.;
            let mut energy = 0.;
            for j in (0..hop).step_by(stride) {
                let v = x[offset + j];
                dot += v * overlap[j];
                energy += v * v;
            }
            dot / (energy + 1e-12f32).sqrt()
        };
        let mut best = center;
        let mut best_score = score(center, 4);
        for offset in (begin..=end).step_by(4) {
            let s = score(offset, 4);
            if s > best_score {
                best = offset;
                best_score = s;
            }
        }
        best_score = score(best, 1);
        for offset in best.saturating_sub(4).max(begin)..=(best + 4).min(end) {
            let s = score(offset, 1);
            if s > best_score {
                best = offset;
                best_score = s;
            }
        }
        for j in 0..hop {
            y[pos + j] += ramp[j] * (x[best + j] - y[pos + j]);
        }
        y.extend_from_slice(&x[best + hop..best + width]);
    }
    y.truncate(n);
    y
}

/// torchaudio.functional.resample defaults, sinc_interp_hann, width 6.
/// Store only taps near each phase center so a nearly coprime rate pair
/// does not require a dense up x down coefficient matrix.
fn resample(x: &[f32], src: usize) -> Vec<f32> {
    let (mut a, mut b) = (src, RATE);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let (down, up) = (src / a, RATE / a);
    let base = up.min(down) as f64 * 0.99;
    let radius = (6. * down as f64 / base).ceil() as isize;
    let mut phases = Vec::with_capacity(up);
    for p in 0..up {
        let start = (p * down / up) as isize - radius;
        let taps = (start..=start + 2 * radius)
            .map(|i| {
                let t = ((i as f32 / down as f32 - p as f32 / up as f32) * base as f32)
                    .clamp(-6., 6.)
                    * PI;
                let w = (t / 6. / 2.).cos();
                let sinc = if t == 0. { 1. } else { t.sin() / t };
                sinc * (w * w * (base / down as f64) as f32)
            })
            .collect::<Vec<_>>();
        phases.push((start, taps));
    }
    let n = (x.len() * up).div_ceil(down);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let (offset, kernel) = &phases[i % up];
        let start = (i / up * down) as isize + offset;
        let mut sum = 0.;
        for (j, &w) in kernel.iter().enumerate() {
            if let Some(&v) = x.get((start + j as isize) as usize) {
                sum = w.mul_add(v, sum);
            }
        }
        y.push(sum);
    }
    y
}

/// 48 kHz K-weighting coefficients from the reference pyloudnorm Meter.
/// Use torchaudio's single-precision direct-form I IIR, not the FIR
/// approximation used when audiotools receives GPU tensors.
fn integrated_lufs(x: &[f32], filter: ReferenceFilter) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if filter == ReferenceFilter::Ada && std::is_x86_feature_detected!("fma") {
        // SAFETY: the runtime feature check covers this function only.
        return unsafe { ada_lufs(x) };
    }
    measure_lufs(x, filter != ReferenceFilter::Separate, false)
}

// On Windows GNU the generic fmaf call can differ from hardware FMA.
// Keep the rest of the executable compatible with older CPUs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn ada_lufs(x: &[f32]) -> f32 {
    measure_lufs(x, true, true)
}

#[inline(always)]
fn measure_lufs(x: &[f32], fused_fir: bool, round_blocks: bool) -> f32 {
    const HOP: usize = RATE / 10;
    const BLOCK: usize = 4 * HOP;
    let mut y = x.to_vec();
    y.resize(x.len().max(RATE / 2), 0.);
    for (b, a) in [
        ([1.5351828, -2.691804, 1.1984262], [-1.6906996, 0.7325047]),
        ([0.9950443, -1.9900886, 0.9950443], [-1.9900763, 0.9901009]),
    ] {
        let (mut x1, mut x2, mut y1, mut y2) = (0., 0., 0., 0.);
        for v in &mut y {
            let input = *v;
            // Match the ordered f32 FIR accumulation of the reference
            // loudness filter. Feedback below uses separate operations.
            let fir = if fused_fir {
                input.mul_add(b[0], f32::mul_add(x1, b[1], x2 * b[2]))
            } else {
                x2 * b[2] + x1 * b[1] + input * b[0]
            };
            *v = fir - y2 * a[1] - y1 * a[0];
            (x2, x1, y2, y1) = (x1, input, y1, *v);
        }
    }
    y.resize(y.len().div_ceil(HOP) * HOP, 0.);
    let energies: Vec<_> = y
        .windows(BLOCK)
        .step_by(HOP)
        .map(|w| {
            let sum = w.iter().map(|&v| f64::from(v * v)).sum::<f64>();
            // AudioTools stores block energies and the gated mean in FP32
            // before applying the channel gains and log10 in FP64.
            if round_blocks {
                f64::from(sum as f32 * (BLOCK as f32).recip())
            } else {
                sum / BLOCK as f64
            }
        })
        .collect();
    let mean_above = |threshold: f64| {
        let mut sum = 0.;
        let mut count = 0;
        for &v in &energies {
            if v > threshold {
                sum += v;
                if round_blocks {
                    sum = f64::from(sum as f32);
                }
                count += 1;
            }
        }
        if round_blocks {
            f64::from(sum as f32 / count.max(1) as f32)
        } else {
            sum / count.max(1) as f64
        }
    };
    let absolute = 10f64.powf((-70. + 0.691) / 10.);
    let relative = 0.1 * mean_above(absolute);
    (10. * mean_above(relative.max(absolute)).log10() - 0.691).max(-70.) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tempo_preserves_pitch() -> Result<()> {
        let x: Vec<_> = (0..RATE)
            .map(|i| (440. * 2. * PI * i as f32 / RATE as f32).sin())
            .collect();
        assert_eq!(tempo(x.clone(), 1.)?, x);
        for speed in [0.25, 0.75, 1.15, 2., 4.] {
            let y = tempo(x.clone(), speed)?;
            assert_eq!(y.len(), (x.len() as f64 / speed).round() as usize);
            let crossings = y.windows(2).filter(|w| w[0] <= 0. && w[1] > 0.).count();
            let hz = crossings as f32 * RATE as f32 / y.len() as f32;
            assert!((hz - 440.).abs() < 6., "speed {speed}, pitch {hz}");
        }
        Ok(())
    }
    #[test]
    #[ignore = "set IRODORI_GOLDEN to a directory with audio.wav plus MP3, Ogg Vorbis and FLAC encodings"]
    fn compressed_speech() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("IRODORI_GOLDEN")?);
        let src = load_reference(&dir.join("audio.wav"), None)?;
        for ext in ["mp3", "flac", "ogg"] {
            let y = load_reference(&dir.join(format!("audio.{ext}")), None)?;
            let dot = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(&u, &v)| f64::from(u) * f64::from(v))
                    .sum::<f64>()
            };
            let cosine = dot(&src, &y) / (dot(&src, &src) * dot(&y, &y)).sqrt();
            println!("{ext} samples {} vs {} cosine {cosine}", y.len(), src.len());
            assert!(src.len().abs_diff(y.len()) <= 1024 && cosine > 0.99);
            if ext == "flac" {
                assert_eq!(src, y);
            }
        }
        Ok(())
    }
    #[test]
    fn signed_pcm_rounding() -> Result<()> {
        let half = 2f32.powi(-32);
        let bytes = wav(&[-2., -1., -0.7, -2. * half, -half, 0., half, 0.3, 1., 2.])?;
        assert_eq!(bytes.len(), 64);
        assert_eq!(
            &bytes[44..],
            &[0, 128, 0, 128, 102, 166, 255, 255, 0, 0, 0, 0, 0, 0, 102, 38, 255, 127, 255, 127]
        );
        assert!(wav(&[f32::NAN]).is_err());
        Ok(())
    }
    #[test]
    fn matches_torchaudio() {
        let x = [0., 1., 0.5, -0.5, 0., 0., 0.];
        for (rate, expected) in [
            (
                44100,
                &[
                    0.003036018,
                    0.9386024,
                    0.71569544,
                    -0.4103799,
                    -0.20328245,
                    0.08697825,
                    -0.0463456,
                    0.02167533,
                ][..],
            ),
            (
                96000,
                &[0.36066964, 0.403_977_8, -0.24489981, 0.08384012][..],
            ),
        ] {
            let y = resample(&x, rate);
            assert_eq!(y.len(), expected.len());
            for (a, b) in y.iter().zip(expected) {
                assert!((a - b).abs() < 2e-6);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ada_loudness_two_seconds() {
        if std::is_x86_feature_detected!("fma") {
            let x: Vec<_> = (0..96000)
                .map(|i| ((i % 129) - 64) as f32 / 1024.)
                .collect();
            // AudioSignal(..., 48000).loudness() on PyTorch 2.10 CPU.
            assert_eq!(integrated_lufs(&x, ReferenceFilter::Ada), -28.645674);
        }
    }
    #[test]
    fn matches_audiotools() {
        let x: Vec<_> = (0..57123)
            .map(|i| ((i % 129) - 64) as f32 / 1024.)
            .collect();
        for (n, expected) in [
            (3100, -36.5556),
            (19200, -29.23649),
            (48000, -28.6464),
            (57123, -28.65773),
        ] {
            for fused in [
                ReferenceFilter::Separate,
                ReferenceFilter::Fused,
                ReferenceFilter::Ada,
            ] {
                let actual = integrated_lufs(&x[..n], fused);
                assert!((actual - expected).abs() < 0.001, "{actual} vs {expected}");
            }
        }
        assert_eq!(integrated_lufs(&[0.; 800], ReferenceFilter::Separate), -70.);
    }
    #[test]
    #[ignore = "set IRODORI_GOLDEN to a tools/golden/capture.py output directory"]
    fn python_audio() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("IRODORI_GOLDEN")?);
        let audio = std::fs::read(dir.join("audio.f32"))?;
        let encoded = wav(bytemuck::cast_slice(&audio))?;
        let path = dir.join("audio.wav");
        ensure!(encoded == std::fs::read(&path)?, "PCM file differs");
        let reference = load_reference(&path, Some(-16.))?;
        let expected = std::fs::read(dir.join("preprocessed.f32"))?;
        let expected: &[f32] = bytemuck::cast_slice(&expected);
        assert_eq!(reference.len(), expected.len());
        let max = reference
            .iter()
            .zip(expected)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        println!("Normalized speech max error {max:e}");
        assert!(max < 1e-4);
        Ok(())
    }
}
