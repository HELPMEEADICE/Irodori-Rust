use crate::device::{Device, T};
use anyhow::{ensure, Result};
use iro_gpu::Op;
pub struct Conditions {
    pub text: T,
    pub speaker: Option<T>,
    pub voice: Option<T>,
    pub style: Option<T>,
    pub prefix: Option<T>,
    pub offset: usize,
    pub plain: Option<T>,
}
impl Device {
    pub fn rope(
        &self,
        x: &T,
        rot: usize,
        theta: f32,
        split: bool,
        start: f32,
        step: f32,
    ) -> Result<T> {
        let heads = x.d / 64;
        self.round(self.op(
            x.rows,
            x.d,
            Op::Rope {
                rows: x.rows,
                heads,
                rot,
                theta,
                split,
                start,
                step,
            },
            x,
            None,
            None,
        )?)
    }
    fn attention(&self, q: &T, k: &T, v: &T, window: usize) -> Result<T> {
        ensure!(
            q.d == k.d && k.d == v.d && k.rows == v.rows,
            "attention shapes"
        );
        self.round(self.op(
            q.rows,
            q.d,
            Op::Attn {
                rows: q.rows,
                keys: k.rows,
                heads: q.d / 64,
                window,
            },
            q,
            Some(k),
            Some(v),
        )?)
    }
    pub fn text(&self, ids: &[u32], kind: &str) -> Result<T> {
        // All transcript variants share weights, but each has its own trace keys.
        let name = match kind {
            "text" | "new" | "plain" => "text",
            "voice" => "caption",
            "style" => "style",
            _ => anyhow::bail!("invalid text branch {kind}"),
        };
        let tower = if name == "text" { "text" } else { "caption" };
        let key = format!("pretrained_{tower}_backbone.backbone");
        if self.trace.is_some() {
            let key = if kind == "text" {
                "ids".to_owned()
            } else {
                format!("{kind}_ids")
            };
            self.dump(
                &key,
                &self.put(&ids.iter().map(|&x| x as f32).collect::<Vec<_>>(), 1)?,
            )?;
        }
        let mut x = self.embedding(&format!("{key}.embeddings.tok_embeddings.weight"), ids)?;
        x = self.norm(&x, &format!("{key}.embeddings.norm"), true)?;
        self.dump(&format!("{kind}_embeddings"), &x)?;
        for i in 0..25 {
            let p = format!("{key}.layers.{i}");
            let h = if i == 0 {
                x.clone()
            } else {
                self.norm(&x, &format!("{p}.attn_norm"), true)?
            };
            if self.trace.is_some() {
                self.dump(&format!("{kind}_attn_norm_{i}"), &h)?;
            }
            let qkv = self.linear(&h, &format!("{p}.attn.Wqkv"))?;
            if self.trace.is_some() {
                self.dump(&format!("{kind}_qkv_{i}"), &qkv)?;
            }
            let local = i % 3 != 0;
            let theta = if local { 10000. } else { 160000. };
            let q = self.rope(&self.slice(&qkv, 0, 768)?, 12, theta, true, 0., 1.)?;
            let k = self.rope(&self.slice(&qkv, 768, 768)?, 12, theta, true, 0., 1.)?;
            let v = self.slice(&qkv, 1536, 768)?;
            if self.trace.is_some() {
                for (name, t) in [("q", &q), ("k", &k), ("v", &v)] {
                    self.dump(&format!("{kind}_{name}_{i}"), t)?;
                }
            }
            let a = self.attention(&q, &k, &v, if local { 64 } else { 0 })?;
            if self.trace.is_some() {
                self.dump(&format!("{kind}_y_{i}"), &a)?;
            }
            let a = self.linear(&a, &format!("{p}.attn.Wo"))?;
            self.dump(&format!("{kind}_layers.{i}.attn"), &a)?;
            x = self.add(&x, &a)?;
            let h = self.norm(&x, &format!("{p}.mlp_norm"), true)?;
            if self.trace.is_some() {
                self.dump(&format!("{kind}_mlp_norm_{i}"), &h)?;
            }
            let h = self.linear(&h, &format!("{p}.mlp.Wi"))?;
            if self.trace.is_some() {
                self.dump(&format!("{kind}_wi_{i}"), &h)?;
            }
            let h = self.round(self.map(
                &self.slice(&h, 0, 3072)?,
                4,
                Some(&self.slice(&h, 3072, 3072)?),
                None,
                1.,
            )?)?;
            if self.trace.is_some() {
                self.dump(&format!("{kind}_geglu_{i}"), &h)?;
            }
            let y = self.linear(&h, &format!("{p}.mlp.Wo"))?;
            if self.trace.is_some() {
                self.dump(&format!("{kind}_wo_{i}"), &y)?;
            }
            x = self.add(&x, &y)?;
            drop(y);
            self.dump(&format!("{kind}_layers.{i}"), &x)?;
        }
        x = self.norm(&x, &format!("{key}.final_norm"), true)?;
        let p = format!("{name}_encoder");
        if self.trace.is_some() {
            self.dump(&format!("{kind}_final_norm"), &x)?;
        }
        let h = self.norm(&x, &format!("{p}.residual_norm"), false)?;
        if self.trace.is_some() {
            self.dump(&format!("{kind}_residual_norm"), &h)?;
        }
        let up = self.linear(&h, &format!("{p}.residual_up"))?;
        if self.trace.is_some() {
            self.dump(&format!("{kind}_residual_up"), &up)?;
        }
        let h = self.silu(&up)?;
        drop(up);
        let projector = self.linear(&x, &format!("{p}.projector"))?;
        if self.trace.is_some() {
            self.dump(&format!("{kind}_residual_silu"), &h)?;
            self.dump(&format!("{kind}_projector"), &projector)?;
        }
        let down = self.linear(&h, &format!("{p}.residual_down"))?;
        if self.trace.is_some() {
            self.dump(&format!("{kind}_residual_down"), &down)?;
        }
        x = self.add(&projector, &down)?;
        drop((projector, down));
        self.dump(&format!("projected_{kind}"), &x)?;
        let y = self.norm(&x, &format!("{name}_norm"), false)?;
        self.dump(kind, &y)?;
        Ok(y)
    }
    pub fn silu(&self, x: &T) -> Result<T> {
        self.round(self.unary(x, 2)?)
    }
    pub fn mlp(&self, x: &T, p: &str) -> Result<T> {
        if x.d == 1280 && self.dtype() == "bf16" && self.prefer_packed_mlp(x.rows) {
            if let Some(y) = self.packed_mlp(x, p)? {
                return Ok(y);
            }
        }
        let a = self.linear(x, &format!("{p}.mlp.w1"))?;
        let b = self.linear(x, &format!("{p}.mlp.w3"))?;
        let detail = self.trace.is_some()
            && p == "prefix_encoder.blocks.0"
            && std::env::var_os("IRO_TRACE_PREFIX").is_some();
        if detail {
            self.dump("prefix_w1_0", &a)?;
            self.dump("prefix_w3_0", &b)?;
        }
        let h = self.measured("swiglu", || {
            self.round(self.map(&a, 3, Some(&b), None, 1.)?)
        })?;
        if self.early_release {
            drop((a, b));
        }
        if detail {
            self.dump("prefix_swiglu_0", &h)?;
        }
        let y = self.linear(&h, &format!("{p}.mlp.w2"))?;
        if detail {
            self.dump("prefix_w2_0", &y)?;
        }
        Ok(y)
    }
    pub fn latent_encoder(&self, z: &T, name: &str) -> Result<T> {
        let p = format!("{name}_encoder");
        let z = if z.rows.is_multiple_of(4) {
            z.clone()
        } else {
            self.cat(&[z, &self.put(&vec![0f32; (4 - z.rows % 4) * 32], 32)?])?
        };
        let mut x = self.linear(&z.shape(z.rows / 4, 128), &format!("{p}.in_proj"))?;
        let detail = self.trace.is_some()
            && name == "prefix"
            && std::env::var_os("IRO_TRACE_PREFIX").is_some();
        if detail {
            self.dump("prefix_in_proj", &x)?;
        }
        x = self.round(self.map(&x, 10, None, None, 1. / 6.)?)?;
        for i in 0..8 {
            let k = format!("{p}.blocks.{i}");
            let h = self.norm(&x, &format!("{k}.attention_norm"), false)?;
            let a = self.joint(&h, &format!("{k}.attention"), &[], &[], 0, None)?;
            if detail && i == 0 {
                self.dump("prefix_attention_0", &a)?;
            }
            x = self.add(&x, &a)?;
            let h = self.norm(&x, &format!("{k}.mlp_norm"), false)?;
            if detail && i == 0 {
                self.dump("prefix_mlp_norm_0", &h)?;
            }
            x = self.add(&x, &self.mlp(&h, &k)?)?;
            self.dump(&format!("{name}_{i}"), &x)?;
        }
        x = self.norm(&x, &format!("{name}_norm"), false)?;
        if name == "speaker" {
            let summary = if self.dtype() == "bf16"
                && std::env::var("IRO_SPEAKER_MEAN")
                    .map_or_else(|_| self.prefer_reference_cfg(), |v| v == "1")
            {
                self.op(
                    1,
                    x.d,
                    Op::SpeakerMean {
                        rows: x.rows,
                        d: x.d,
                    },
                    &x,
                    None,
                    None,
                )?
            } else {
                self.mean(&x)?
            };
            x = self.cat(&[&summary, &x])?
        }
        self.dump(name, &x)?;
        Ok(x)
    }
    pub fn joint(
        &self,
        x: &T,
        p: &str,
        ctx: &[&(T, T)],
        gaps: &[(usize, usize)],
        offset: usize,
        trace_layer: Option<usize>,
    ) -> Result<T> {
        let project = |s: &str| self.measured("qkv_gate", || self.linear(x, &format!("{p}.{s}")));
        let qk = |s: &str| -> Result<T> {
            let y = self.norm(&project(&format!("w{s}"))?, &format!("{p}.{s}_norm"), false)?;
            self.measured("rope", || {
                self.rope(
                    &y,
                    if x.d == 768 { 12 } else { 10 },
                    10000.,
                    false,
                    offset as f32,
                    1.,
                )
            })
        };
        let y = self.joint_sdpa(qk("q")?, qk("k")?, project("wv")?, ctx, gaps, trace_layer)?;
        let h = self.round(self.map(&y, 5, Some(&project("gate")?), None, 1.)?)?;
        self.measured("attention_output", || self.linear(&h, &format!("{p}.wo")))
    }
    /// Only the linears and the head-wise norms span branches. Positions
    /// restart at the continuation offset and each branch has its own keys.
    pub fn cfg_joint(
        &self,
        x: &T,
        p: &str,
        parts: &[Vec<&(T, T)>],
        gaps: &[Vec<(usize, usize)>],
        offset: usize,
        trace_layer: Option<usize>,
    ) -> Result<T> {
        if gaps.iter().all(Vec::is_empty) {
            if let Some(h) = self.packed_attention(x, p, parts, offset)? {
                return self.measured("attention_output", || self.linear(&h, &format!("{p}.wo")));
            }
        }
        let rows = x.rows / parts.len();
        let project = |s: &str| self.measured("qkv_gate", || self.linear(x, &format!("{p}.{s}")));
        let q = self.norm(&project("wq")?, &format!("{p}.q_norm"), false)?;
        let k = self.norm(&project("wk")?, &format!("{p}.k_norm"), false)?;
        let v = project("wv")?;
        let gate = project("gate")?;
        let all = self.empty(x.rows, x.d)?;
        let direct = self.direct_branch(rows);
        for (j, ctx) in parts.iter().enumerate() {
            let mask = gaps.get(j).map_or(&[][..], Vec::as_slice);
            if mask.is_empty()
                && direct
                && self.joint_branch(&all, [&q, &k, &v], ctx, rows, j * rows, offset)?
            {
                continue;
            }
            let rot = |t| {
                self.measured("rope_slice", || {
                    self.rope(
                        &self.range(t, j * rows, rows)?,
                        10,
                        10000.,
                        false,
                        offset as f32,
                        1.,
                    )
                })
            };
            let y = self.joint_sdpa(
                rot(&q)?,
                rot(&k)?,
                self.range(&v, j * rows, rows)?,
                ctx,
                mask,
                trace_layer.filter(|_| j == 0),
            )?;
            self.copy(&all, &y, 0, j * y.len(), y.len())?;
        }
        // Once every branch has been submitted, the ordered GPU stream
        // can reuse its projections for the gate and output projection.
        if self.early_release {
            drop((q, k, v));
        }
        let product = self.map(&all, 5, Some(&gate), None, 1.)?;
        if self.early_release {
            drop((all, gate));
        }
        let h = self.round(product)?;
        self.measured("attention_output", || self.linear(&h, &format!("{p}.wo")))
    }
    fn joint_sdpa(
        &self,
        q: T,
        mut k: T,
        mut v: T,
        ctx: &[&(T, T)],
        gaps: &[(usize, usize)],
        trace_layer: Option<usize>,
    ) -> Result<T> {
        if !ctx.is_empty() {
            k = self.cat(
                &std::iter::once(&k)
                    .chain(ctx.iter().map(|kv| &kv.0))
                    .collect::<Vec<_>>(),
            )?;
            v = self.cat(
                &std::iter::once(&v)
                    .chain(ctx.iter().map(|kv| &kv.1))
                    .collect::<Vec<_>>(),
            )?;
        }
        if let Some(i) = trace_layer {
            for (name, t) in [("q", &q), ("k", &k), ("v", &v)] {
                self.dump(&format!("attn_{name}_{i}"), t)?;
            }
        }
        let y = self.measured("attention", || {
            // Both 12-head latent encoders pass an all-valid mask in the
            // reference. Its presence can change which SDPA kernel runs.
            let encoder = q.d == 768 && ctx.is_empty() && self.prefer_encoder_attention();
            if !gaps.is_empty() || encoder {
                if let Some(y) = self.masked_attention(&q, &k, &v, gaps)? {
                    return self.round(y);
                }
            }
            self.attention(&q, &k, &v, 0)
        })?;
        if let Some(i) = trace_layer {
            self.dump(&format!("attn_y_{i}"), &y)?;
        }
        Ok(y)
    }
    pub fn gated(&self, x: &T, gate: &T, y: &T) -> Result<T> {
        self.add(x, &self.round(self.map(y, 1, Some(gate), None, 1.)?)?)
    }
}
