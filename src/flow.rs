use crate::{
    device::{Device, ScheduleCache, T},
    model::Conditions,
};
use anyhow::{ensure, Result};
use iro_gpu::Op;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct Sampling {
    #[serde(alias = "steps")]
    pub num_steps: usize,
    pub cfg_scale_text: f32,
    pub cfg_scale_speaker: f32,
    pub cfg_scale_voice: f32,
    pub cfg_scale_style: f32,
    pub cfg_scale_tag: f32,
    pub cfg_min_t: f64,
    pub cfg_max_t: f64,
    pub cfg_min_t_voice: f64,
    pub cfg_min_t_style: f64,
    pub cfg_min_t_tag: f64,
    pub cfg_guidance_mode: String,
    pub t_schedule_mode: String,
    pub sway_coeff: f32,
    pub truncation_factor: Option<f32>,
    pub rescale_k: Option<f64>,
    pub rescale_sigma: Option<f64>,
    pub speaker_kv_scale: Option<f32>,
    pub speaker_kv_max_layers: Option<usize>,
    pub speaker_kv_min_t: Option<f32>,
    pub speaker_uncond_mode: String,
    pub context_kv_cache: bool,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            num_steps: 40,
            cfg_scale_text: 3.,
            cfg_scale_speaker: 5.,
            cfg_scale_voice: 3.,
            cfg_scale_style: 5.,
            cfg_scale_tag: 5.,
            cfg_min_t: 0.5,
            cfg_max_t: 1.,
            cfg_min_t_voice: 0.7,
            cfg_min_t_style: 0.7,
            cfg_min_t_tag: 0.7,
            cfg_guidance_mode: "independent".into(),
            t_schedule_mode: "linear".into(),
            sway_coeff: -1.,
            truncation_factor: None,
            rescale_k: None,
            rescale_sigma: None,
            speaker_kv_scale: None,
            speaker_kv_max_layers: None,
            speaker_kv_min_t: None,
            speaker_uncond_mode: "mask".into(),
            context_kv_cache: true,
        }
    }
}
impl Sampling {
    /// The plain text branch has coefficient tag - text. Equal scales
    /// alone are insufficient when the tag has a later activation threshold.
    pub(crate) fn needs_tag_branch(&self) -> bool {
        let text = self.cfg_scale_text.max(0.);
        self.cfg_scale_tag != text || (text > 0. && self.cfg_min_t_tag > self.cfg_min_t)
    }
    fn schedule(&self) -> Result<Vec<f32>> {
        ensure!((1..=1000).contains(&self.num_steps), "invalid steps");
        ensure!(
            matches!(
                self.cfg_guidance_mode.as_str(),
                "independent" | "alternating"
            ),
            "bad guidance mode"
        );
        ensure!(
            matches!(self.t_schedule_mode.as_str(), "linear" | "sway"),
            "bad time schedule"
        );
        let n = self.num_steps;
        let step = 1. / n as f32;
        let times: Vec<_> = (0..=n)
            .map(|i| {
                let mut u = if i < n.div_ceil(2) {
                    i as f32 * step
                } else {
                    (-(n as f32 - i as f32)).mul_add(step, 1.)
                };
                if self.t_schedule_mode == "sway" {
                    u = (u + self.sway_coeff * ((std::f32::consts::FRAC_PI_2 * u).cos() + u - 1.))
                        .clamp(0., 1.)
                }
                (1. - u) * 0.999
            })
            .collect();
        ensure!(
            times.windows(2).all(|a| a[0] > a[1]),
            "schedule must decrease"
        );
        Ok(times)
    }
    fn branches(&self, c: &Conditions, t: f64, step: usize) -> Vec<(usize, f32)> {
        let mut a = vec![];
        if t > self.cfg_max_t {
            return a;
        }
        let txt = if t >= self.cfg_min_t {
            self.cfg_scale_text.max(0.)
        } else {
            0.
        };
        if txt > 0. {
            a.push((0, txt))
        }
        for (i, (present, scale, min)) in [
            (c.speaker.is_some(), self.cfg_scale_speaker, self.cfg_min_t),
            (
                c.voice.is_some(),
                self.cfg_scale_voice,
                self.cfg_min_t_voice,
            ),
            (
                c.style.is_some(),
                self.cfg_scale_style,
                self.cfg_min_t_style,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if present && scale > 0. && t >= min {
                a.push((i + 1, scale))
            }
        }
        if c.plain.is_some() {
            let tag = if t >= self.cfg_min_t_tag.max(self.cfg_min_t) {
                self.cfg_scale_tag
            } else {
                0.
            };
            if tag != txt {
                a.push((5, tag - txt))
            }
        }
        if self.cfg_guidance_mode == "alternating" && !a.is_empty() {
            let choices: Vec<_> = (0..4)
                .filter(|i| a.iter().any(|&(j, _)| j == *i || (*i == 0 && j == 5)))
                .collect();
            let pick = choices[step % choices.len()];
            a.retain(|&(j, _)| j == pick || (pick == 0 && j == 5))
        }
        a
    }
}
type Kv = Vec<Vec<Option<(T, T)>>>;
struct Mod {
    shift: T,
    scale: T,
    gate: T,
}
// The reference SDPA groups keys before it masks missing conditions. Restore
// internal gaps in those groups without materializing blank rows. Trailing
// masked rows have no valid key after them and require no offset correction.
fn key_gaps(rows: usize, active: [usize; 5], widths: [usize; 5]) -> Vec<(usize, usize)> {
    let mut offset = rows;
    let mut pending = 0;
    let mut spans = Vec::new();
    for (len, width) in active.into_iter().zip(widths) {
        if len != 0 && pending != 0 {
            spans.push((offset, pending));
            pending = 0;
        }
        offset += len;
        pending += width - len;
    }
    spans
}

#[test]
fn plain_branch_can_only_be_elided_at_zero_weight() {
    let mut s = Sampling {
        cfg_scale_tag: 3.,
        cfg_min_t_tag: 0.,
        ..Default::default()
    };
    assert!(!s.needs_tag_branch());
    s.cfg_min_t_tag = s.cfg_min_t + 0.1;
    assert!(s.needs_tag_branch());
    s.cfg_scale_text = -1.;
    s.cfg_scale_tag = 0.;
    assert!(!s.needs_tag_branch());
    s.cfg_scale_tag = 1.;
    assert!(s.needs_tag_branch());
}

#[test]
fn condition_gaps_follow_cfg_and_tag_lengths() {
    let widths = [6, 2, 4, 4, 13];
    assert_eq!(key_gaps(48, [6, 0, 0, 0, 13], widths), [(54, 10)]);
    assert_eq!(key_gaps(48, [0, 0, 0, 0, 13], widths), [(48, 16)]);
    assert_eq!(key_gaps(48, [3, 0, 4, 0, 13], widths), [(51, 5), (55, 4)]);
    assert!(key_gaps(48, [6, 0, 0, 0, 0], widths).is_empty());
}

enum BlockMod<'a> {
    Split(Mod),
    Packed(&'a T, usize),
}
impl Device {
    fn project_branches(&self, input: &T, parts: usize, op: impl Fn(&T) -> Result<T>) -> Result<T> {
        if parts == 1 {
            return op(input);
        }
        ensure!(parts > 0 && input.rows.is_multiple_of(parts), "CFG rows");
        let rows = input.rows / parts;
        let mut outputs = Vec::with_capacity(parts);
        for j in 0..parts {
            outputs.push(op(&self.range(input, j * rows, rows)?)?);
        }
        self.cat(&outputs.iter().collect::<Vec<_>>())
    }
    fn contexts(&self, c: &Conditions, speaker_noise: Option<&T>) -> Result<Kv> {
        let mut layers = vec![];
        for i in 0..12 {
            let p = format!("blocks.{i}.attention");
            let mut ctx = vec![];
            for (name, x) in [
                ("text", Some(&c.text)),
                ("speaker", c.speaker.as_ref()),
                ("voice", c.voice.as_ref()),
                ("style", c.style.as_ref()),
                ("latent", c.prefix.as_ref()),
                ("text", c.plain.as_ref()),
                ("speaker", speaker_noise),
            ] {
                ctx.push(if let Some(x) = x {
                    let mut k = self.norm(
                        &self.linear(x, &format!("{p}.wk_{name}"))?,
                        &format!("{p}.k_norm"),
                        false,
                    )?;
                    if name == "latent" {
                        k = self.rope(&k, 10, 10000., false, 0., 4.)?
                    }
                    Some((k, self.linear(x, &format!("{p}.wv_{name}"))?))
                } else {
                    None
                });
            }
            if self.trace.is_some() {
                for (label, kv) in [
                    "text", "speaker", "voice", "style", "latent", "plain", "noise",
                ]
                .iter()
                .zip(&ctx)
                {
                    if let Some((k, v)) = kv {
                        self.dump(&format!("kv_{i}_{label}_k"), k)?;
                        self.dump(&format!("kv_{i}_{label}_v"), v)?;
                    }
                }
            }
            layers.push(ctx);
        }
        Ok(layers)
    }
    fn time_table(&self, times: &[f32]) -> Result<T> {
        let h = self.timestep(times)?;
        self.dump("timestep", &h)?;
        let h = self.cond_embed(h)?;
        self.dump("time_table", &h)?;
        Ok(h)
    }
    fn cond_embed(&self, mut h: T) -> Result<T> {
        for i in [0, 2, 4] {
            h = self.linear(&h, &format!("cond_module.{i}"))?;
            if i != 4 {
                h = self.silu(&h)?
            }
        }
        Ok(h)
    }
    fn modulation(&self, time: &T, p: &str) -> Result<Mod> {
        let inputs = self.modulation_inputs(time)?;
        self.modulation_from(&inputs, p, false)
    }
    fn modulation_inputs(&self, time: &T) -> Result<[(T, T); 3]> {
        let prepare = |j: usize| -> Result<(T, T)> {
            let x = self.slice(time, j * 1280, 1280)?;
            let h = self.silu(&x)?;
            Ok((x, h))
        };
        Ok([prepare(0)?, prepare(1)?, prepare(2)?])
    }
    fn modulation_from(&self, inputs: &[(T, T); 3], p: &str, gemv: bool) -> Result<Mod> {
        let part = |j: usize, name: &str| -> Result<T> {
            let (x, activated) = &inputs[j];
            let h = self.linear_rows(activated, &format!("{p}.{name}_down"), gemv)?;
            self.add(x, &self.linear_rows(&h, &format!("{p}.{name}_up"), gemv)?)
        };
        Ok(Mod {
            shift: part(0, "shift")?,
            scale: self.round(self.map(&part(1, "scale")?, 9, None, None, 1.)?)?,
            gate: self.round(self.unary(&part(2, "gate")?, 6)?)?,
        })
    }
    fn apply_mod(&self, x: &T, m: &BlockMod<'_>, branch: Option<&T>) -> Result<T> {
        match m {
            BlockMod::Packed(table, index) => self.op(
                x.rows,
                x.d,
                Op::Modulate {
                    rows: x.rows,
                    index: *index,
                    gated: branch.is_some(),
                },
                x,
                Some(table),
                branch,
            ),
            BlockMod::Split(m) => match branch {
                Some(y) => self.gated(x, &m.gate, y),
                None => self.round(self.map(x, 8, Some(&m.scale), Some(&m.shift), 1.)?),
            },
        }
    }
    fn adaln(&self, x: &T, m: &BlockMod<'_>) -> Result<T> {
        if let BlockMod::Packed(table, index) = m {
            if let Some(y) = self.packed_adaln(x, table, *index)? {
                return Ok(y);
            }
        }
        let w = self.cached("ones", || self.put(&[1f32; 1280], 1280))?;
        let h = self.op(
            x.rows,
            x.d,
            Op::Norm {
                rows: x.rows,
                d: 1280,
                groups: 1,
                layer: false,
            },
            x,
            Some(&w),
            None,
        )?;
        self.apply_mod(&h, m, None)
    }
    // Layout [layer, sublayer, shift|scale|gate, step, channel].
    // Only the most recent schedule survives a request. Slice selects all
    // 72 vectors with a single dispatch before replaying the captured graph.
    // Partition timesteps by reduction order. Multiple guidance branches
    // receive identical copies of the same embedding. Keep one per step,
    // except when a duplicate is necessary to select the MMA path.
    fn schedule_groups(
        &self,
        table: &T,
        batches: &[usize],
        mut run: impl FnMut(T, usize, usize, bool) -> Result<()>,
    ) -> Result<()> {
        if !self.group_modulations() {
            for (i, &m) in batches.iter().enumerate() {
                let row = self.range(table, i, 1)?;
                run(self.cat(&vec![&row; m])?, i, 1, false)?;
            }
            return Ok(());
        }
        let mut start = 0;
        for group in batches.chunk_by(|a, b| (*a == 1) == (*b == 1)) {
            let single = group[0] == 1;
            let rows = group.len();
            let mut block = self.range(table, start, rows)?;
            if rows == 1 && !single {
                block = self.cat(&[&block, &block])?;
            }
            run(block, start, rows, single)?;
            start += rows;
        }
        Ok(())
    }
    fn precompute_modulations(
        &self,
        schedule: &[f32],
        batches: Vec<usize>,
    ) -> Result<(T, Option<T>)> {
        if let Some(cache) = &*self.schedule_cache.borrow() {
            if cache.times == schedule && cache.batches == batches {
                return Ok((cache.table.clone(), Some(cache.packed.clone())));
            }
        }
        self.schedule_cache.borrow_mut().take();
        let times = &schedule[..schedule.len() - 1];
        let table = if batches.is_empty() {
            self.time_table(times)?
        } else {
            let h = self.timestep(times)?;
            self.dump("timestep", &h)?;
            let table = self.empty(times.len(), 3840)?;
            for (i, &m) in batches.iter().enumerate() {
                let row = self.range(&h, i, 1)?;
                let item = self.cond_embed(self.cat(&vec![&row; m])?)?;
                self.copy(&table, &item, 0, i * 3840, 3840)?;
            }
            self.dump("time_table", &table)?;
            table
        };
        let packed = self.empty(72, table.rows * 1280)?;
        self.measured("adaln_precompute", || {
            if batches.is_empty() {
                self.pack_modulations(&table, &packed, 0, table.rows, false)?;
            } else {
                self.schedule_groups(&table, &batches, |block, start, rows, single| {
                    self.pack_modulations(&block, &packed, start, rows, single)
                })?;
            }
            Ok(())
        })?;
        self.dump("modulations", &packed)?;
        *self.schedule_cache.borrow_mut() = Some(ScheduleCache {
            times: schedule.to_vec(),
            batches,
            table: table.clone(),
            packed: packed.clone(),
        });
        Ok((table, Some(packed)))
    }
    fn pack_modulations(
        &self,
        table: &T,
        packed: &T,
        start: usize,
        rows: usize,
        gemv: bool,
    ) -> Result<()> {
        // All 24 sublayers read the same three slices and their rounded
        // SiLU values. Only the first row of a duplicated step is copied.
        let inputs = self.modulation_inputs(table)?;
        let mut offset = 0;
        for i in 0..12 {
            for name in ["attention", "mlp"] {
                let m = self.modulation_from(&inputs, &format!("blocks.{i}.{name}_adaln"), gemv)?;
                for v in [m.shift, m.scale, m.gate] {
                    self.copy(packed, &v, 0, offset + start * 1280, rows * 1280)?;
                    offset += packed.d;
                }
            }
        }
        Ok(())
    }
    fn block_mod<'a>(
        &self,
        packed: Option<&'a T>,
        index: usize,
        time: &T,
        p: &str,
        fused: bool,
    ) -> Result<BlockMod<'a>> {
        match packed {
            Some(x) if fused => Ok(BlockMod::Packed(x, index)),
            Some(x) => Ok(BlockMod::Split(Mod {
                shift: self.range(x, index, 1)?,
                scale: self.range(x, index + 1, 1)?,
                gate: self.range(x, index + 2, 1)?,
            })),
            None => self.modulation(time, p).map(BlockMod::Split),
        }
    }
    fn scale_speaker(&self, kv: &mut Kv, scale: f32, s: &Sampling) -> Result<()> {
        for ctx in kv.iter_mut().take(s.speaker_kv_max_layers.unwrap_or(12)) {
            for i in [1, 6] {
                if let Some((k, v)) = ctx[i].as_mut() {
                    *k = self.round(self.map(k, 10, None, None, scale)?)?;
                    *v = self.round(self.map(v, 10, None, None, scale)?)?;
                }
            }
        }
        Ok(())
    }
    fn speaker_noise(&self, x: &T, seed: u64) -> Result<T> {
        let flat = x.shape(x.len(), 1);
        let avg = self.op(
            1,
            1,
            Op::Mean {
                rows: x.len(),
                d: 1,
            },
            &flat,
            None,
            None,
        )?;
        let centered = self.map(&flat, 0, Some(&avg), None, -1.)?;
        let square = self.map(&centered, 1, Some(&centered), None, 1.)?;
        let variance = self.op(
            1,
            1,
            Op::Mean {
                rows: x.len(),
                d: 1,
            },
            &square,
            None,
            None,
        )?;
        let std = (self.read(&variance)?[0] * x.len() as f32 / (x.len() - 1) as f32)
            .sqrt()
            .max(1e-6);
        let std = self.round(self.put(&[std], 1)?)?;
        let noise = self.round(self.normal(x.rows, x.d, seed, 1)?)?;
        self.round(self.map(&noise, 1, Some(&std), None, 1.)?)
    }
    pub fn flow(&self, c: &Conditions, noise: &T, s: &Sampling, seed: u64) -> Result<T> {
        let ts = s.schedule()?;
        ensure!(
            matches!(s.speaker_uncond_mode.as_str(), "mask" | "noise"),
            "invalid speaker_uncond_mode"
        );
        ensure!(
            matches!((s.rescale_k, s.rescale_sigma), (None, None))
                || (s.rescale_k.unwrap_or(0.) > 0. && s.rescale_sigma.unwrap_or(0.) > 0.),
            "positive rescale_k and rescale_sigma must be supplied together"
        );
        let speaker_noise = if s.speaker_uncond_mode == "noise" && s.cfg_scale_speaker > 0. {
            c.speaker
                .as_ref()
                .map(|x| self.speaker_noise(x, seed))
                .transpose()?
        } else {
            None
        };
        let mut kv = self.measured("condition_kv", || self.contexts(c, speaker_noise.as_ref()))?;
        if self.profiling() {
            let bytes: usize = kv
                .iter()
                .flatten()
                .flatten()
                .map(|(k, v)| k.capacity() + v.capacity())
                .sum();
            eprintln!("initial_kv_bytes={bytes}");
        }
        let threshold = s.speaker_kv_min_t.unwrap_or(0.9);
        if let Some(k) = s.speaker_kv_scale {
            ensure!(
                k > 0. && (0.0..=1.0).contains(&threshold),
                "invalid speaker KV options"
            );
            self.scale_speaker(&mut kv, k, s)?;
        }
        let reference = self.reference_schedule();
        let bf16_flag = |key: &str| {
            self.dtype() == "bf16" && std::env::var(key).map_or(reference, |v| v == "1")
        };
        let (table, packed) = if s.num_steps <= 128 && std::env::var_os("IRO_NO_TABLE").is_none() {
            let batches = if bf16_flag("IRO_CFG_TABLE") {
                ts[..s.num_steps]
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| {
                        if s.cfg_guidance_mode == "independent" {
                            1 + s.branches(c, t as f64, i).len()
                        } else {
                            1
                        }
                    })
                    .collect()
            } else {
                vec![]
            };
            self.measured("time_and_modulations", || {
                self.precompute_modulations(&ts, batches)
            })?
        } else {
            (self.time_table(&ts[..s.num_steps])?, None)
        };
        let current = packed.as_ref().map(|_| self.empty(72, 1280)).transpose()?;
        let fused = self.prefer_modulate() && std::env::var_os("IRO_NO_MODULATE").is_none();
        let mut z = self.round(self.range(noise, 0, noise.rows)?)?;
        self.dump("noise", &z)?;
        if let Some(factor) = s.truncation_factor {
            ensure!(factor > 0., "invalid truncation");
            z = self.round(self.map(&z, 10, None, None, factor)?)?
        }
        let time = self.empty(1, 3840)?;
        let dt = self.empty(1, 1)?;
        let deltas = self.put(&ts.windows(2).map(|v| v[1] - v[0]).collect::<Vec<_>>(), 1)?;
        // PyTorch multiplies a BF16 tensor by a zero-dimensional scalar.
        // Cast the difference, not the two endpoints, at the velocity precision.
        let deltas = if bf16_flag("IRO_BF16_DT") {
            self.round(deltas)?
        } else {
            deltas
        };
        let graph = s.rescale_k.is_none()
            && s.speaker_kv_scale.is_none()
            && s.context_kv_cache
            && s.cfg_guidance_mode == "independent"
            && !self.profiling()
            && self.trace.is_none()
            && std::env::var_os("IRO_NO_GRAPH").is_none();
        // alternating_velocity evaluates its two branches separately. Keep
        // the reference GEMM row count for attention, MLP and output alike.
        let reference_cfg = reference && self.prefer_reference_cfg();
        let separate = s.cfg_guidance_mode == "alternating"
            && self.dtype() == "bf16"
            && std::env::var("IRO_ALTERNATING_SPLIT").map_or(reference_cfg, |v| v == "1");
        let batch_cfg = !separate && bf16_flag("IRO_BATCH_CFG");
        let direct_branch = self.direct_branch(noise.rows);
        // Dropping text still leaves speaker keys in branch two. Their
        // original offsets determine the BF16 softmax tile boundaries.
        let later_keys =
            c.speaker.is_some() || c.voice.is_some() || c.style.is_some() || c.prefix.is_some();
        let restore_gaps = reference && self.prefer_condition_gaps(later_keys);
        let widths = [
            c.text.rows.max(c.plain.as_ref().map_or(0, |v| v.rows)),
            c.speaker.as_ref().map_or(2, |v| v.rows),
            c.voice.as_ref().map_or(4, |v| v.rows),
            c.style.as_ref().map_or(4, |v| v.rows),
            c.prefix.as_ref().map_or(1, |v| v.rows),
        ];
        let trace_step = if self.trace.is_some() {
            Some(std::env::var("IRO_TRACE_STEP").map_or(Ok(0), |value| value.parse::<usize>())?)
        } else {
            None
        };
        // Lazy weight uploads cancel recording on cold start. On warm
        // requests the first step can already seed the first branch graph.
        let capture_first = graph
            && noise.rows <= 256
            && self.warm_capture()
            && s.num_steps > 1
            && s.branches(c, ts[0] as f64, 0) == s.branches(c, ts[1] as f64, 1);
        let mut recorded = None;
        for (step, pair) in ts.windows(2).enumerate() {
            let detail = trace_step == Some(step);
            if step > 0 && !s.context_kv_cache && s.speaker_kv_scale.is_none() {
                kv = self.contexts(c, speaker_noise.as_ref())?
            }
            let branches = s.branches(c, pair[0] as f64, step);
            let count = 1 + branches.len();
            let projections = if separate { count } else { 1 };
            self.dump(&format!("step_{step}"), &z)?;
            if let (Some(p), Some(cur)) = (&packed, &current) {
                self.dispatch(
                    Op::Slice {
                        rows: 72,
                        stride: p.d,
                        start: step * 1280,
                        d: 1280,
                    },
                    cur,
                    p,
                    None,
                    None,
                )?;
            }
            if packed.is_none() || step == 0 || detail {
                self.copy(&time, &table, step * 3840, 0, 3840)?;
            }
            self.copy(&dt, &deltas, step, 0, 1)?;
            if graph && recorded.as_ref() == Some(&branches) && self.replay()? {
                continue;
            }
            let capture =
                graph && (step > 0 || capture_first) && recorded.as_ref() != Some(&branches);
            if capture {
                self.graph_begin()
            }
            let projected = self.linear(&z, "in_proj")?;
            if detail {
                self.dump("time", &time)?;
                self.dump("in_proj", &projected)?
            }
            let mut x = if count == 1 {
                projected
            } else {
                self.cat(&vec![&projected; count])?
            };
            let branch_key = |j: usize, k: usize| -> Option<usize> {
                let skip = if j == 0 {
                    usize::MAX
                } else {
                    branches[j - 1].0
                };
                match (k, skip) {
                    (1, 1) if speaker_noise.is_some() => Some(6),
                    (0, 5) => Some(5),
                    _ if k == skip => None,
                    _ => Some(k),
                }
            };
            let gaps = if restore_gaps {
                (0..count)
                    .map(|j| {
                        let lengths = std::array::from_fn(|k| {
                            branch_key(j, k)
                                .and_then(|idx| kv[0][idx].as_ref())
                                .map_or(0, |(k, _)| k.rows)
                        });
                        key_gaps(z.rows, lengths, widths)
                    })
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            for (i, ctx) in kv.iter().enumerate() {
                let key = format!("blocks.{i}");
                let m = self.block_mod(
                    current.as_ref(),
                    6 * i,
                    &time,
                    &format!("{key}.attention_adaln"),
                    fused,
                )?;
                let h = self.measured("attention_adaln", || self.adaln(&x, &m))?;
                if detail {
                    self.dump(&format!("attention_in_{i}"), &h)?;
                }
                let parts: Vec<_> = (0..count)
                    .map(|j| {
                        (0..5)
                            .filter_map(|k| ctx[branch_key(j, k)?].as_ref())
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let trace_layer = detail.then_some(i);
                let att = if batch_cfg && (count > 1 || direct_branch) {
                    let att = self.cfg_joint(
                        &h,
                        &format!("{key}.attention"),
                        &parts,
                        &gaps,
                        c.offset,
                        trace_layer,
                    )?;
                    if trace_layer.is_some() {
                        let first = self.range(&att, 0, z.rows)?;
                        self.dump(&format!("attention_{i}"), &first)?;
                        self.copy(&att, &first, 0, 0, first.len())?;
                    }
                    att
                } else {
                    let mut a = Vec::with_capacity(count);
                    for (j, ctx) in parts.iter().enumerate() {
                        let row = if count == 1 {
                            h.clone()
                        } else {
                            self.range(&h, j * z.rows, z.rows)?
                        };
                        a.push(self.joint(
                            &row,
                            &format!("{key}.attention"),
                            ctx,
                            gaps.get(j).map_or(&[], Vec::as_slice),
                            c.offset,
                            trace_layer.filter(|_| j == 0),
                        )?);
                    }
                    if detail {
                        self.dump(&format!("attention_{i}"), &a[0])?
                    }
                    if count == 1 {
                        a.pop().unwrap()
                    } else {
                        self.cat(&a.iter().collect::<Vec<_>>())?
                    }
                };
                if self.early_release {
                    drop(h);
                }
                x = self.apply_mod(&x, &m, Some(&att))?;
                if self.early_release {
                    drop((att, m));
                }
                let m = self.block_mod(
                    current.as_ref(),
                    6 * i + 3,
                    &time,
                    &format!("{key}.mlp_adaln"),
                    fused,
                )?;
                x = self.measured("mlp_branch", || {
                    self.apply_mod(
                        &x,
                        &m,
                        Some(
                            &self.project_branches(&self.adaln(&x, &m)?, projections, |h| {
                                let probe = detail
                                    && i == 0
                                    && projections == 1
                                    && std::env::var_os("IRO_TRACE_MLP").is_some();
                                if probe {
                                    self.dump("mlp_in", h)?;
                                }
                                let y = self.mlp(h, &key)?;
                                if probe {
                                    self.dump("mlp_out", &y)?;
                                }
                                Ok(y)
                            })?,
                        ),
                    )
                })?;
                if detail {
                    self.dump(&format!("block_{i}"), &self.range(&x, 0, z.rows)?)?;
                    self.dump(&format!("block_all_{i}"), &x)?;
                }
            }
            let normalized = self.norm(&x, "out_norm", false)?;
            if detail {
                self.dump("rf_out_norm", &normalized)?;
            }
            let all =
                self.project_branches(&normalized, projections, |h| self.linear(h, "out_proj"))?;
            drop(normalized);
            if detail {
                self.dump("rf_out_proj", &all)?;
            }
            self.dump(&format!("velocity_{step}"), &all)?;
            let full = if count == 1 {
                all.clone()
            } else {
                self.range(&all, 0, z.rows)?
            };
            let v = self.measured("cfg", || {
                let mut v = full.clone();
                for (i, &(_, scale)) in branches.iter().enumerate() {
                    let drop = self.range(&all, (i + 1) * z.rows, z.rows)?;
                    let diff = self.round(self.map(&full, 0, Some(&drop), None, -1.)?)?;
                    v = self.add(&v, &self.round(self.map(&diff, 10, None, None, scale)?)?)?;
                }
                if let (Some(k), Some(sigma)) = (s.rescale_k, s.rescale_sigma) {
                    let t = pair[0] as f64;
                    let remain = 1. - t;
                    let power = (remain / t).powi(2) * sigma * sigma;
                    let ratio = (power + 1.) / (power / k + 1.);
                    let data = self.add(
                        &self.round(self.map(&v, 10, None, None, remain as f32)?)?,
                        &z,
                    )?;
                    let adjusted = self.round(self.map(&data, 10, None, None, ratio as f32)?)?;
                    let centered = self.round(self.map(&adjusted, 0, Some(&z), None, -1.)?)?;
                    v = self.round(self.map(&centered, 10, None, None, (1. / remain) as f32)?)?;
                }
                Ok(v)
            })?;
            if let Some(k) = s.speaker_kv_scale {
                if pair[1] < threshold && pair[0] >= threshold {
                    self.scale_speaker(&mut kv, k.recip(), s)?
                }
            }
            self.measured("euler", || {
                let next = self.add(&z, &self.round(self.map(&v, 1, Some(&dt), None, 1.)?)?)?;
                self.copy(&z, &next, 0, 0, z.len())
            })?;
            if capture {
                self.graph_end()?;
                recorded = Some(branches)
            }
        }
        self.dump(&format!("step_{}", s.num_steps), &z)?;
        self.dump("latent", &z)?;
        Ok(z)
    }
}
#[test]
fn schedule() {
    let t = Sampling::default().schedule().unwrap();
    assert_eq!(t.len(), 41);
    assert_eq!(t[0], 0.999);
    assert_eq!(t[40], 0.);
    assert!(t[19] > 0.5 && t[20] < 0.5);
}
