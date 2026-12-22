use super::{
    device::{Adapter, Instance},
    dispatch::{
        Grid, ADALN, ADALN_PACK, ATTN_GATE, ATTN_INPUT, ATTN_NORM, ATTN_PROJ, CONV96, EFFICIENT,
        ELEMENT, FMA_MLP, JOINT, LAYER768, MASKED, MLP_DOWN, MLP_GATE, MONO, NORM, NORM64,
        PACK_ROWS, PREFIX, PROJECTION, RES1, RES7, RMS1280, SHADERS, SHUFFLE, UP96,
    },
    memory::{Arena, Buffer, STAGE},
};
use anyhow::{ensure, Context, Result};
use ash::{vk, Device};
use iro_gpu::{Backend, Id, Op};
use std::{io::Cursor, ptr};
mod attention;
mod graph;
#[cfg(test)]
mod joint_probe;
mod profile;
mod residual;
#[cfg(test)]
mod tail;
use super::dispatch::{
    dit_interval, parallel_down, ATTN_KV, ATTN_XE, CONV_PACK, CONV_XE, ENCODER_K16, PACK_KV, RF_K8,
    RF_PACK, RF_TILED, SHORT_DOWN, SHORT_GATE, SHORT_PROJ, SPLIT6, TILED_DOWN, TILED_GATE,
    TILED_PROJ, VAE7, VAE_LINEAR, VAE_RES1, VAE_RES7,
};
use graph::{Node, Replay};

const BATCH: usize = 1024;
// Reuse the RF workspace for transposed DACVAE activations, including halos.
const XE_BYTES: usize = 32 * 1024 * 1024;
// Every gate dispatch writes complete 32-row tiles. Retain one maximum
// allocation so that all captured command buffers see the same address.
const MLP_BYTES: usize = 3000usize.next_multiple_of(32) * 3680 * 2;
const COMPUTE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;

struct Vulkan {
    profile: Option<profile::Profile>,
    _instance: Instance,
    adapter: Adapter,
    dev: Device,
    queue: vk::Queue,
    arena: Arena,
    staging: Option<Buffer>,
    mapped: *mut u8,
    cursor: u64,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    done: vk::Fence,
    descriptor_pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    sets: Vec<vk::DescriptorSet>,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    pipelines: Vec<vk::Pipeline>,
    pending: usize,
    failed: bool,
    round_linear: bool,
    fp16: bool,
    small_mma: bool,
    reference_rf: bool,
    decode_batch: usize,
    replay_batch: u32,
    pack_gate: bool,
    cta_gate: bool,
    cta_down: bool,
    cta_projection: bool,
    short_mlp: bool,
    mid_projection: bool,
    mlp_scratch: Option<Id>,
    residual_scratch: Option<Id>,
    mma_tail: bool,
    norm64: bool,
    fma_mlp: bool,
    tiled_rf: bool,
    xe_conv: bool,
    wide_mlp: bool,
    rf_bias: bool,
    rf_split: bool,
    text_split: bool,
    dit_rope: bool,
    legacy_gelu: bool,
    dit_split: bool,
    gemv_pair: bool,
    vae: bool,

    vae_weights: Option<Id>,
    group_modulations: bool,
    joint_limit: usize,
    register_attention: bool,
    long_joint: bool,
    efficient: bool,
    split_k: bool,
    capture: Option<Vec<Node>>,
    graph: Option<Replay>,
    retired: Vec<Replay>,
    replays: u32,
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            if let Some(profile) = self.profile.take() {
                profile.finish(self);
            }
            let d = &self.dev;
            d.destroy_command_pool(self.pool, None);
            self.graph = None;
            self.retired.clear();
            d.destroy_fence(self.done, None);
            for pipeline in self.pipelines.drain(..) {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline_cache(self.cache, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            self.arena = Arena::default();
            if let Some(stage) = self.staging.take() {
                if !self.mapped.is_null() {
                    d.unmap_memory(stage.memory);
                }
                drop(stage);
            }
            d.destroy_device(None);
        }
    }
}

pub fn open(index: usize) -> Result<Box<dyn Backend>> {
    Ok(open_device(
        index,
        std::env::var("IRO_VULKAN_SMALL_MMA").as_deref() != Ok("0"),
    )?)
}
fn open_device(index: usize, small_mma: bool) -> Result<Box<Vulkan>> {
    open_config(index, small_mma, option("IRO_VULKAN_RF", true))
}

fn option(key: &str, default: bool) -> bool {
    std::env::var(key).map_or(default, |value| value == "1")
}

const RTX_4080_SUPER: u32 = 0x2702;

fn reference_device(
    nvidia32: bool,
    id: u32,
    mma: bool,
    shuffle: bool,
    shared: u32,
    ada: bool,
) -> bool {
    nvidia32 && (id == 0x2c19 || (ada && id == RTX_4080_SUPER)) && mma && shuffle && shared >= 41216
}

// Return (split width, leading residue from the end of each split).
// SM89 uses K64 for the 125/500/1000-row down projections, but not 250.
// Restrict changes to measured CFG shapes, including the single branch.
fn projection_plan(ada: bool, m: usize, n: usize, k: usize) -> (usize, u32) {
    if ada {
        match (m, n, k) {
            (125 | 250, 1280, 1280) => return (0, 0),
            (125, 1280, 3680) => return (920, 24),
            (250, 1280, 3680) => return (920, 0),
            (500, 1280, 1280) => return (640, 0),
            (500, 1280, 3680) => return (1840, 48),
            (1000, 1280, 3680) => return (0, 32),
            _ => {}
        }
    }
    (dit_interval(m, n, k), 0)
}

#[test]
fn ada_cfg_projections() {
    for (rows, square, down, tail) in [
        (125, 0, 920, 24),
        (250, 0, 920, 0),
        (500, 640, 1840, 48),
        (1000, 0, 0, 32),
    ] {
        assert_eq!(projection_plan(true, rows, 1280, 1280), (square, 0));
        assert_eq!(projection_plan(true, rows, 1280, 3680), (down, tail));
        assert_eq!(projection_plan(true, rows, 3680, 1280), (0, 0));
        for m in [rows - 1, rows, rows + 1] {
            for k in [1280, 3680] {
                let base = (dit_interval(m, 1280, k), 0);
                assert_eq!(projection_plan(false, m, 1280, k), base);
                if m != rows {
                    assert_eq!(projection_plan(true, m, 1280, k), base);
                }
            }
        }
    }
}

fn ada_text_split(ada_rf: bool, m: usize, n: usize, k: usize) -> bool {
    ada_rf && matches!((m, n, k), (97..=128, 768, 3072))
}

#[test]
fn ada_text_split_boundaries() {
    for m in 96..=129 {
        assert!(!ada_text_split(false, m, 768, 3072));
        assert_eq!(ada_text_split(true, m, 768, 3072), (97..=128).contains(&m));
        assert!(!ada_text_split(true, m, 768, 768));
        assert!(!ada_text_split(true, m, 1280, 3072));
    }
}

#[test]
fn rf_device_guards() {
    assert!(reference_device(true, 0x2c19, true, true, 49152, false));
    assert!(!reference_device(
        true,
        RTX_4080_SUPER,
        true,
        true,
        49152,
        false
    ));
    assert!(!reference_device(true, 0x2c18, true, true, 49152, true));
    for id in [0x2c19, RTX_4080_SUPER] {
        assert!(reference_device(true, id, true, true, 41216, true));
        assert!(!reference_device(false, id, true, true, 49152, true));
        assert!(!reference_device(true, id, false, true, 49152, true));
        assert!(!reference_device(true, id, true, false, 49152, true));
        assert!(!reference_device(true, id, true, true, 41215, true));
    }
}

fn open_config(index: usize, small_mma: bool, requested_rf: bool) -> Result<Box<Vulkan>> {
    let instance = Instance::new()?;
    let mut adapter = instance
        .adapters()?
        .into_iter()
        .nth(index)
        .context("Vulkan device index out of range")?;
    let queue_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(adapter.family)
        .queue_priorities(&[1.0]);
    unsafe {
        let fast = if adapter.mma && std::env::var_os("IRO_VULKAN_NO_MMA").is_none() {
            super::coop::create(&instance, adapter.gpu, &[queue_info]).ok()
        } else {
            None
        };
        adapter.mma = fast.is_some();
        let dev = if let Some(dev) = fast {
            dev
        } else {
            instance.raw.create_device(
                adapter.gpu,
                &vk::DeviceCreateInfo::default().queue_create_infos(&[queue_info]),
                None,
            )?
        };
        let queue = dev.get_device_queue(adapter.family, 0);
        let norm64 = adapter.preferred("IRO_VULKAN_NORM64");
        let xe_conv = adapter.raptor && option("IRO_VULKAN_XE_CONV", true);
        let tiled_rf = adapter.raptor && option("IRO_VULKAN_TILED_RF", true);
        let fma_mlp = adapter.preferred("IRO_VULKAN_FMA_MLP");
        let wide_mlp = adapter.preferred("IRO_VULKAN_FMA_WIDE");
        let reference_rf = requested_rf
            && small_mma
            && reference_device(
                adapter.nvidia32,
                adapter.props.device_id,
                adapter.mma,
                adapter.shuffle,
                adapter.props.limits.max_compute_shared_memory_size,
                option("IRO_VULKAN_SM89_RF", false),
            )
            && !SHADERS[EFFICIENT].is_empty()
            && !super::coop::SHORT_SHADER.is_empty();
        let sdpa = std::env::var("IRO_VULKAN_SDPA")
            .unwrap_or_else(|_| if reference_rf { "efficient8" } else { "" }.to_owned());
        let welford = option("IRO_VULKAN_WELFORD", reference_rf);
        let rms = option("IRO_VULKAN_RMS1280", reference_rf);
        let ada_rf = reference_rf && adapter.props.device_id == RTX_4080_SUPER;
        let mut engine = Box::new(Vulkan {
            profile: None,
            _instance: instance,
            adapter,
            dev,
            queue,
            arena: Arena::default(),
            staging: None,
            mapped: ptr::null_mut(),
            cursor: 0,
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            done: vk::Fence::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            sets: Vec::new(),
            layout: vk::PipelineLayout::null(),
            cache: vk::PipelineCache::null(),
            pipelines: Vec::new(),
            pending: 0,
            failed: false,
            round_linear: false,
            fp16: false,
            small_mma,
            reference_rf,
            decode_batch: if ada_rf {
                std::env::var("IRO_VULKAN_DECODE_BATCH")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(32)
            } else {
                0
            },
            replay_batch: if ada_rf && option("IRO_VULKAN_SINGLE_REPLAY", true) {
                1
            } else {
                2
            },
            pack_gate: option(
                "IRO_VULKAN_MLP_PACK",
                reference_rf && option("IRO_VULKAN_CTA", true),
            ),
            cta_gate: false,
            cta_down: false,
            cta_projection: false,
            mid_projection: option("IRO_VULKAN_MID_PROJECTION", reference_rf),
            short_mlp: option("IRO_VULKAN_MLP_SHORT", reference_rf),
            mlp_scratch: None,
            residual_scratch: None,
            mma_tail: option("IRO_VULKAN_MMA_TAIL", reference_rf),
            norm64,
            fma_mlp,
            tiled_rf,
            xe_conv,
            wide_mlp,
            rf_bias: std::env::var("IRO_VULKAN_RF_BIAS").as_deref() == Ok("1"),
            rf_split: option("IRO_VULKAN_RF_SPLIT", reference_rf),
            text_split: option("IRO_VULKAN_TEXT_SPLIT", reference_rf),
            dit_rope: option("IRO_VULKAN_ROPE", reference_rf),
            legacy_gelu: std::env::var("IRO_VULKAN_GELU").map_or(ada_rf, |mode| mode == "legacy"),
            dit_split: option("IRO_VULKAN_DIT_SPLIT", reference_rf),
            vae: false,

            vae_weights: None,
            group_modulations: option("IRO_VULKAN_GROUP_MOD", true),
            // An explicit opt-in preserves the original unrestricted diagnostic.
            joint_limit: if option("IRO_VULKAN_JOINT", false) {
                usize::MAX
            } else {
                128
            },
            register_attention: false,
            long_joint: option("IRO_VULKAN_LONG_JOINT", true),
            gemv_pair: option("IRO_VULKAN_GEMV_PAIR", reference_rf),
            efficient: matches!(sdpa.as_str(), "efficient" | "efficient8"),
            split_k: sdpa == "efficient8",
            capture: None,
            graph: None,
            retired: Vec::new(),
            replays: 0,
        });
        engine.init(welford, rms)?;
        if reference_rf
            && (!engine.adapter.mma
                || !engine.adapter.shuffle
                || engine.pipelines.len() <= SHADERS.len() + 1
                || (welford && engine.pipelines[LAYER768] == vk::Pipeline::null())
                || (rms && engine.pipelines[RMS1280] == vk::Pipeline::null())
                || (matches!(sdpa.as_str(), "efficient" | "efficient8") && !engine.efficient))
        {
            eprintln!("Vulkan RF pipeline unavailable, retrying without the preset");
            drop(engine);
            return open_config(index, small_mma, false);
        }
        engine.profile = profile::Profile::new(&engine)?;
        Ok(engine)
    }
}

impl Vulkan {
    fn enqueue(&mut self, grid: Grid, buffers: [vk::DescriptorBufferInfo; 4]) -> Result<()> {
        self.record()?;
        let node = Node { grid, buffers };
        unsafe {
            node.record(self, self.cmd, self.sets[self.pending - 1]);
            if let Some(p) = &mut self.profile {
                p.dispatched(&self.dev, self.cmd, &node.grid);
            }
        }
        if let Some(capture) = &mut self.capture {
            if capture.len() < 8192 {
                capture.push(node);
            } else {
                self.capture = None;
            }
        }
        Ok(())
    }

    unsafe fn barrier(&self, cmd: vk::CommandBuffer) {
        let scope = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let all = writes | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ;
        self.dev.cmd_pipeline_barrier(
            cmd,
            scope,
            scope,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(writes)
                .dst_access_mask(all)],
            &[],
            &[],
        );
    }

    unsafe fn init(&mut self, welford: bool, rms: bool) -> Result<()> {
        let d = &self.dev;
        let staging = Buffer::new(d, &self.adapter.mem, STAGE, true)?;
        self.mapped = d
            .map_memory(staging.memory, 0, STAGE, vk::MemoryMapFlags::empty())?
            .cast();
        self.staging = Some(staging);
        self.pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(self.adapter.family),
            None,
        )?;
        self.cmd = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1),
        )?[0];
        self.done = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(ty)
            .descriptor_count(4 * BATCH as u32)];
        self.descriptor_pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(BATCH as u32)
                .pool_sizes(&sizes),
            None,
        )?;
        let bindings = [0, 1, 2, 3].map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(COMPUTE)
        });
        self.set_layout = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?;
        self.sets = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.descriptor_pool)
                .set_layouts(&[self.set_layout; BATCH]),
        )?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(COMPUTE)
            .size(48)];
        self.layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&[self.set_layout])
                .push_constant_ranges(&push),
            None,
        )?;
        self.cache = d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)?;
        let xe_long = self.adapter.raptor && option("IRO_VULKAN_XE_LONG", true);
        // Q[32][17], K/V[16][17] in vec4, plus 32x17 scalar scores.
        let xe_attention = xe_long
            && self.adapter.props.limits.max_compute_shared_memory_size
                >= (32 + 2 * 16) * 17 * 16 + 32 * 17 * 4;
        for (i, bytes) in SHADERS
            .into_iter()
            .chain(self.adapter.mma.then_some(super::coop::SHADER))
            .enumerate()
        {
            if i == NORM64 {
                self.norm64 &= self.adapter.shuffle;
            }
            if i == EFFICIENT && self.efficient {
                self.efficient = self.adapter.shuffle
                    && self.adapter.mma
                    && !bytes.is_empty()
                    && self.adapter.props.limits.max_compute_shared_memory_size >= 41216;
                if !self.efficient {
                    eprintln!("Vulkan BF16 SDPA unavailable, using FP32 attention");
                }
            }
            if matches!(
                i,
                VAE7 | VAE_RES7 | VAE_LINEAR | VAE_RES1 | super::dispatch::VAE_PACK
            ) || (i == ATTN_XE && !xe_attention)
                || (i == RF_K8 && !(xe_long && self.tiled_rf))
                || (i == SHUFFLE && !self.adapter.shuffle)
                || (i == NORM64 && !self.norm64)
                || (matches!(i, CONV_PACK | CONV_XE) && !self.xe_conv)
                || (matches!(i, RF_PACK | RF_TILED) && !self.tiled_rf)
                || (i == FMA_MLP && !self.fma_mlp)
                || (i == EFFICIENT && !self.efficient)
                || (matches!(i, ATTN_INPUT | ATTN_PROJ | ATTN_NORM | ATTN_GATE)
                    && (!self.reference_rf
                        || !self.efficient
                        || !self.split_k
                        || !self.norm64
                        || !self.dit_rope
                        || bytes.is_empty()
                        || !option("IRO_VULKAN_PACKED_ATTN", false)))
                || (matches!(i, SHORT_PROJ | SHORT_GATE | SHORT_DOWN)
                    && (!self.reference_rf
                        || bytes.is_empty()
                        || !self.dit_split
                        || !option(
                            if i == SHORT_PROJ {
                                "IRO_VULKAN_SHORT_PROJ"
                            } else {
                                "IRO_VULKAN_SHORT_GATE"
                            },
                            true,
                        )))
                || (matches!(i, TILED_PROJ | TILED_GATE | TILED_DOWN)
                    && (!self.reference_rf
                        || bytes.is_empty()
                        || !option(
                            match i {
                                TILED_PROJ => "IRO_VULKAN_TILED_PROJ",
                                TILED_GATE => "IRO_VULKAN_TILED_GATE",
                                _ => "IRO_VULKAN_TILED_DOWN",
                            },
                            true,
                        )))
                || (matches!(i, PACK_KV | ATTN_KV)
                    && (!self.reference_rf
                        || !self.efficient
                        || !self.split_k
                        || self.adapter.props.limits.max_compute_shared_memory_size < 44288
                        || bytes.is_empty()
                        || !option("IRO_VULKAN_PAD", true)
                        || !option("IRO_VULKAN_NATIVE_PAIR", true)
                        || !option("IRO_VULKAN_KV", true)))
                || (i == SPLIT6
                    && (!self.reference_rf
                        || !self.dit_split
                        || bytes.is_empty()
                        || self.adapter.props.limits.max_compute_shared_memory_size < 30720
                        || self.adapter.props.limits.max_compute_work_group_invocations < 192
                        || !option("IRO_VULKAN_PARALLEL_K", true)))
                || (i == PREFIX
                    && (!self.reference_rf
                        || bytes.is_empty()
                        || !option("IRO_VULKAN_PREFIX", false)))
                || (i == MASKED
                    && (!self.reference_rf
                        || !self.efficient
                        || !self.split_k
                        || !option("IRO_VULKAN_MASKED", false)))
                || (i == ENCODER_K16
                    && (!self.reference_rf
                        || !self.efficient
                        || !option("IRO_VULKAN_ENCODER_K16", false)))
                || (i == JOINT
                    && (!self.reference_rf
                        || !self.efficient
                        || !self.split_k
                        || !self.dit_rope
                        || !option("IRO_VULKAN_JOINT", true)))
                || (i == MONO && !self.adapter.preferred("IRO_MONO7"))
                || (i == CONV96 && !self.adapter.preferred("IRO_VULKAN_CONV96"))
                || (i == LAYER768 && (!self.adapter.shuffle || !welford))
                || (i == RMS1280 && (!self.adapter.shuffle || !rms))
                || (i == UP96 && (!self.reference_rf || !option("IRO_VULKAN_UP96", true)))
                || (matches!(i, ADALN | ADALN_PACK)
                    && (!self.reference_rf
                        || self.pipelines[RMS1280] == vk::Pipeline::null()
                        || !option("IRO_VULKAN_ADALN", true)))
                || (matches!(i, RES7 | RES1) && !option("IRO_RESIDUAL7", self.reference_rf))
                || (matches!(i, PACK_ROWS | PROJECTION)
                    && (!self.reference_rf
                        || bytes.is_empty()
                        || (!option("IRO_VULKAN_PROJECT", true)
                            && !(i == PACK_ROWS && self.pack_gate))))
                || (matches!(i, MLP_GATE | MLP_DOWN)
                    && (!self.reference_rf
                        || !self.mma_tail
                        || bytes.is_empty()
                        || !option("IRO_VULKAN_MLP", true)))
            {
                self.pipelines.push(vk::Pipeline::null());
                continue;
            }
            let specialize = (i == SHADERS.len() && self.mma_tail)
                || (i == NORM && option("IRO_VULKAN_WEIGHT", false))
                || (i == MLP_GATE && self.pack_gate)
                || (i == EFFICIENT && self.split_k)
                || (i == FMA_MLP && self.wide_mlp)
                || matches!(i, RES7 | PROJECTION | UP96 | PREFIX | ATTN_INPUT);
            let mode = match i {
                ELEMENT if option("IRO_VULKAN_SNAKE", false) => 1,
                RES7 if option("IRO_VULKAN_SNAKE", false) => 2,
                JOINT
                    if self.adapter.props.limits.max_compute_shared_memory_size >= 44288
                        && option("IRO_VULKAN_PAD", true) =>
                {
                    7
                }
                ATTN_KV => 9,
                SPLIT6 => 6,
                SHORT_GATE => 1,
                TILED_PROJ => 3,
                TILED_GATE => 4,
                TILED_DOWN => 5,
                SHORT_DOWN | JOINT => 2,
                ATTN_GATE => 3,
                MASKED => 4,
                ENCODER_K16 => 5,
                // K8 arithmetic is unchanged. The padded Q/K/V tiles need
                // 3 * 64 * 36 words, plus 64 * 64 scores and 64 scales.
                EFFICIENT
                    if self.reference_rf
                        && self.split_k
                        && self.adapter.props.limits.max_compute_shared_memory_size >= 44288
                        && option("IRO_VULKAN_PAD", true) =>
                {
                    if option("IRO_VULKAN_NATIVE_PAIR", true) {
                        8
                    } else {
                        6
                    }
                }
                _ => u32::from(specialize),
            };
            if i == ATTN_KV
                && option("IRO_VULKAN_REGISTER_ATTN", true)
                && self.try_register_attention()?
            {
                self.register_attention = true;
                continue;
            }
            const CTA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlp_cta.spv"));
            if (matches!(i, MLP_DOWN | PROJECTION)
                || (i == MLP_GATE && self.pack_gate && option("IRO_VULKAN_GATE_CTA", true)))
                && !CTA.is_empty()
                && self.adapter.props.limits.max_compute_shared_memory_size >= 28672
                && option("IRO_VULKAN_CTA", true)
            {
                match self.create_pipeline(CTA, if i == MLP_GATE { 2 } else { mode }) {
                    Ok(pipeline) => {
                        self.cta_gate |= i == MLP_GATE;
                        self.cta_down |= i == MLP_DOWN;
                        self.cta_projection |= i == PROJECTION;
                        self.pipelines.push(pipeline);
                        continue;
                    }
                    Err(error) => eprintln!("Vulkan CTA disabled for pipeline {i}: {error}"),
                }
            }
            match self.create_pipeline(bytes, mode) {
                Ok(pipeline) => self.pipelines.push(pipeline),
                Err(error)
                    if matches!(
                        i,
                        SHUFFLE
                            | NORM64
                            | ATTN_XE
                            | RF_K8
                            | CONV_PACK
                            | CONV_XE
                            | RF_PACK
                            | RF_TILED
                            | FMA_MLP
                            | EFFICIENT
                            | JOINT
                            | ADALN
                            | ADALN_PACK
                            | UP96
                            | MASKED
                            | ENCODER_K16
                            | PACK_KV
                            | ATTN_KV
                            | TILED_PROJ
                            | TILED_GATE
                            | TILED_DOWN
                            | SHORT_PROJ
                            | SPLIT6
                            | SHORT_GATE
                            | SHORT_DOWN
                            | PREFIX
                            | ATTN_INPUT
                            | ATTN_PROJ
                            | ATTN_NORM
                            | ATTN_GATE
                            | MONO
                            | CONV96
                            | LAYER768
                            | RMS1280
                            | RES7
                            | RES1
                            | MLP_GATE
                            | MLP_DOWN
                            | PACK_ROWS
                            | PROJECTION
                    ) || i == SHADERS.len() =>
                {
                    eprintln!("Vulkan optional pipeline {i} disabled: {error}");
                    match i {
                        EFFICIENT => self.efficient = false,
                        CONV_PACK | CONV_XE => self.xe_conv = false,
                        RF_PACK | RF_TILED => self.tiled_rf = false,
                        FMA_MLP => self.fma_mlp = false,
                        NORM64 => self.norm64 = false,
                        SHUFFLE => self.adapter.shuffle = false,
                        ATTN_XE | RF_K8 | MONO | CONV96 | LAYER768 | RMS1280 | RES7 | RES1
                        | MLP_GATE | MLP_DOWN | PACK_ROWS | PROJECTION | JOINT | ADALN | SPLIT6
                        | ADALN_PACK | UP96 | MASKED | PACK_KV | ATTN_KV | TILED_PROJ
                        | TILED_GATE | TILED_DOWN | SHORT_PROJ | SHORT_GATE | SHORT_DOWN
                        | PREFIX | ATTN_INPUT | ATTN_PROJ | ATTN_NORM | ATTN_GATE | ENCODER_K16 => {
                        }
                        _ => self.adapter.mma = false,
                    }
                    self.pipelines.push(vk::Pipeline::null());
                }
                Err(error) => return Err(error).with_context(|| format!("Vulkan pipeline {i}")),
            }
        }
        if self.adapter.mma && !super::coop::SHORT_SHADER.is_empty() && self.small_mma {
            match self.create_pipeline(super::coop::SHORT_SHADER, 0) {
                Ok(pipeline) => self.pipelines.push(pipeline),
                Err(error) => eprintln!("Vulkan small matrix pipeline disabled: {error}"),
            }
        }
        Ok(())
    }

    fn pack_vae7(
        &mut self,
        w: vk::DescriptorBufferInfo,
        n: usize,
        tiled: bool,
    ) -> Result<vk::DescriptorBufferInfo> {
        // RF has finished. Leave the residual parameter header untouched.
        // Tiled residuals can occupy the rest of the same page.
        let bytes = (n * n * 7 * 2) as u64;
        let align = self
            .adapter
            .props
            .limits
            .min_storage_buffer_offset_alignment
            .max(16);
        let offset = if n <= 384 {
            ((n + 4) * n * 4) as u64
        } else {
            0
        }
        .next_multiple_of(align);
        let shared = self
            .mlp_scratch
            .filter(|_| !tiled && self.capture.is_none())
            .map(|id| self.arena.view(id))
            .transpose()?;
        let mut packed = if let Some(mut v) = shared.filter(|v| v.range >= offset + bytes) {
            v.offset += offset;
            v
        } else {
            let id = if let Some(id) = self.vae_weights {
                id
            } else {
                let id = self.alloc(768 * 768 * 7 * 2)?;
                self.vae_weights = Some(id);
                id
            };
            self.arena.view(id)?
        };
        packed.range = bytes;
        let mut constants = [0; 12];
        constants[0] = n as u32;
        self.enqueue(
            Grid {
                shader: super::dispatch::VAE_PACK,
                groups: [(n / 16) as u32, (n / 32) as u32, 1],
                constants,
            },
            [packed, w, w, w],
        )?;
        Ok(packed)
    }
    fn gemv_mode(&self, n: usize, k: usize) -> u32 {
        match (self.gemv_pair, n, k) {
            (true, 3840, 1280) => 1,
            (true, 1280, 192) => 2,
            (true, 1280, 512) => 3,
            _ => 0,
        }
    }
    fn packed_buffer(&mut self) -> Result<Option<vk::DescriptorBufferInfo>> {
        let bytes = if self.xe_conv {
            XE_BYTES
        } else if self.tiled_rf
            || self.prefer_packed_mlp()
            || self.prefer_joint_attention()
            || self.prefer_packed_attention()
        {
            MLP_BYTES
        } else {
            3008 * 1280 * 2
        };
        let id = match self.mlp_scratch {
            Some(id) => id,
            None => match self.alloc(bytes) {
                Ok(id) => {
                    self.mlp_scratch = Some(id);
                    id
                }
                Err(err) => {
                    eprintln!("Vulkan packed workspace unavailable: {err}");
                    return Ok(None);
                }
            },
        };
        let view = self.arena.view(id)?;
        Ok((view.range >= bytes as u64).then_some(view))
    }

    // Cooperative matrix component order is implementation-dependent.
    // Run the probe in the actual candidate pipeline, before recording any
    // user graph. A zero row count is reserved for this single dispatch.
    unsafe fn try_register_attention(&mut self) -> Result<bool> {
        const CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention_register.spv"));
        if CODE.is_empty() {
            return Ok(false);
        }
        let pipeline = match self.create_pipeline(CODE, 0) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                eprintln!("Vulkan register attention unavailable: {error}");
                return Ok(false);
            }
        };
        let mut flags = [0u32; 128];
        let id = match self.alloc(std::mem::size_of_val(&flags)) {
            Ok(id) => id,
            Err(error) => {
                self.dev.destroy_pipeline(pipeline, None);
                eprintln!("Vulkan fragment probe allocation failed: {error}");
                return Ok(false);
            }
        };
        self.pipelines.push(pipeline);
        let view = self.arena.view(id)?;
        self.upload(id, bytemuck::cast_slice(&flags))?;
        self.enqueue(
            Grid {
                shader: ATTN_KV,
                groups: [1; 3],
                constants: [0; 12],
            },
            [view; 4],
        )?;
        // Propagate queue failures. Only a completed probe can select a layout.
        self.download(id, bytemuck::cast_slice_mut(&mut flags))?;
        self.free(id)?;
        if flags == [1; 128] {
            return Ok(true);
        }
        self.pipelines.pop();
        self.dev.destroy_pipeline(pipeline, None);
        eprintln!("Vulkan register attention disabled: incompatible fragment layout");
        Ok(false)
    }

    fn use_long_joint(&self, rows: usize) -> bool {
        self.long_joint && self.register_attention && (1024..=1500).contains(&rows)
    }

    unsafe fn create_pipeline(&self, bytes: &[u8], mode: u32) -> Result<vk::Pipeline> {
        let code = ash::util::read_spv(&mut Cursor::new(bytes))?;
        let d = &self.dev;
        let module =
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .module(module)
            .stage(COMPUTE)
            .name(c"main");
        let entries = [vk::SpecializationMapEntry::default().constant_id(0).size(4)];
        let enabled = mode.to_ne_bytes();
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&enabled);
        if mode != 0 {
            stage = stage.specialization_info(&spec);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.layout);
        let result = d.create_compute_pipelines(self.cache, &[info], None);
        d.destroy_shader_module(module, None);
        match result {
            Ok(pipelines) => Ok(pipelines[0]),
            Err((partial, error)) => {
                for pipeline in partial {
                    d.destroy_pipeline(pipeline, None);
                }
                Err(error.into())
            }
        }
    }

    fn ada_rf(&self) -> bool {
        self.reference_rf && self.adapter.props.device_id == RTX_4080_SUPER
    }

    fn projection_interval(&self, m: usize, n: usize, k: usize) -> usize {
        projection_plan(self.ada_rf(), m, n, k).0
    }

    // Three 128-row tiles give the 1280-wide CTA only 30 workgroups.
    // Keep the wider gate on CTA and preserve all split-K boundaries.
    fn use_mid_projection(&self, rows: usize, shader: usize) -> bool {
        self.mid_projection
            && (289..=384).contains(&rows)
            && self.pipelines[shader] != vk::Pipeline::null()
    }

    // Only one command buffer is in flight. Each dispatch has its own immutable
    // descriptor set until the batch fence signals. Host writes use disjoint
    // slices of a persistent staging mapping and are visible upon submission.
    fn record(&mut self) -> Result<()> {
        ensure!(
            !self.failed,
            "Vulkan queue unavailable after failed submission"
        );
        if self.pending == BATCH
            || (self.pending > 0 && self.profile.as_ref().is_some_and(|p| p.serial))
        {
            self.sync()?;
        }
        unsafe {
            if self.pending == 0 {
                self.dev.begin_command_buffer(
                    self.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            self.barrier(self.cmd);
            if let Some(p) = &mut self.profile {
                p.begin(&self.dev, self.cmd);
            }
        }
        self.pending += 1;
        Ok(())
    }
}

impl Vulkan {
    fn dispatch_mlp(
        &mut self,
        out: Id,
        x: Id,
        weights: [Id; 3],
        rows: usize,
        tiled: bool,
    ) -> Result<bool> {
        let min_rows = if self.short_mlp {
            self.packed_mlp_min_rows()
        } else {
            1024
        };
        if !self.prefer_packed_mlp() || !(min_rows..=self.packed_mlp_max_rows()).contains(&rows) {
            return Ok(false);
        }
        // The wide down shader cannot combine split-K partials.
        if self.pipelines[SHORT_DOWN] == vk::Pipeline::null()
            && self.projection_interval(rows, 1280, 3680) != 0
        {
            return Ok(false);
        }
        ensure!(out != x && !weights.contains(&out), "MLP output alias");
        let [input, output] = [self.arena.view(x)?, self.arena.view(out)?];
        let [gate, up, down] = weights;
        let gate = self.arena.view(gate)?;
        let up = self.arena.view(up)?;
        let down = self.arena.view(down)?;
        ensure!(
            [input, output]
                .iter()
                .all(|v| v.range >= (rows * 1280 * 4) as u64)
                && [gate, up, down].iter().all(|v| v.range >= 3680 * 1280 * 2),
            "undersized packed MLP buffer"
        );
        let Some(hidden) = self.packed_buffer()? else {
            return Ok(false);
        };
        let grid = |shader, n, k, columns| {
            let mut constants = [0; 12];
            constants[..3].copy_from_slice(&[rows as u32, n, k]);
            Grid {
                shader,
                groups: [columns, rows.div_ceil(32) as u32, 1],
                constants,
            }
        };
        let gate_input = if self.pack_gate {
            // MLP_DOWN overwrites this allocation only after the gate
            // reads it. Even with 31 padded rows the packed input fits.
            let mut pack = grid(PACK_ROWS, 1280, 1280, 1);
            pack.constants[11] = u32::from(tiled);
            pack.groups = [pack.groups[1] * 40, 1, 1];
            self.enqueue(pack, [output, input, input, input])?;
            output
        } else {
            input
        };
        if rows <= 288 {
            let tiled_down = tiled && self.prefer_tiled_weight(rows, 1280, 3680);
            let mut gate_grid = grid(SHORT_GATE, 3680, 1280, 3680 / 16);
            if tiled {
                gate_grid.shader = TILED_GATE;
            }
            gate_grid.constants[6] = u32::from(tiled_down);
            gate_grid.constants[7] = self.projection_interval(rows, 3680, 1280) as u32;
            self.enqueue(gate_grid, [hidden, gate_input, gate, up])?;
            let mut down_grid = grid(SHORT_DOWN, 1280, 3680, 1280 / 32);
            let (interval, tail) = projection_plan(self.ada_rf(), rows, 1280, 3680);
            down_grid.constants[7] = interval as u32;
            down_grid.constants[8] = tail;
            if tiled_down {
                down_grid.shader = TILED_DOWN;
            } else if parallel_down(interval) && self.pipelines[SPLIT6] != vk::Pipeline::null() {
                down_grid.shader = SPLIT6;
            }
            self.enqueue(down_grid, [output, hidden, down, down])?;
            return Ok(true);
        }
        // Three CFG branches can exceed the 3008-row hidden allocation.
        // Pack once in the first half of output, then consume the suffix
        // first. Its FP32 result starts beyond all packed input. Keep the
        // same descriptor bases so replay observes every RAW/WAR hazard.
        // Cap the suffix at 12 row tiles (120 down-projection workgroups).
        // The prefix fits in 24 tiles and 2 * split >= rows throughout.
        let split = if rows > 3000 {
            (rows - 1536).max(1536)
        } else {
            rows
        };
        for (offset, count) in [(split, rows - split), (0, split)] {
            if count == 0 {
                continue;
            }
            let mut expand = grid(MLP_GATE, 3680, 1280, 3680 / 32);
            if self.cta_gate {
                expand.constants[0] = count as u32;
                expand.constants[3] = offset as u32;
                expand.groups = [3680u32.div_ceil(64), count.div_ceil(128) as u32, 1];
            }
            self.enqueue(expand, [hidden, gate_input, gate, up])?;
            let mut project = grid(MLP_DOWN, 1280, 3680, 1280 / 64);
            let (interval, tail) = projection_plan(self.ada_rf(), rows, 1280, 3680);
            project.constants[8] = tail;
            if (self.cta_down && self.use_mid_projection(rows, SHORT_DOWN)) || interval != 0 {
                project.constants[7] = interval as u32;
                // The gate writes packed BF16. Only the final tile reads
                // padding in scratch, and short.comp masks those stores.
                project.shader = SHORT_DOWN;
                project.groups[0] = 1280 / 32;
            } else if self.cta_down {
                project.constants[0] = count as u32;
                project.constants[3] = offset as u32;
                project.groups = [10, count.div_ceil(128) as u32, 1];
            }
            self.enqueue(project, [output, hidden, down, down])?;
        }
        Ok(true)
    }
}
impl Backend for Vulkan {
    fn prefer_encoder_attention(&self) -> bool {
        self.reference_schedule() && self.pipelines[ENCODER_K16] != vk::Pipeline::null()
    }
    fn prefer_masked_attention(&self) -> bool {
        self.reference_schedule() && self.pipelines[MASKED] != vk::Pipeline::null()
    }
    fn masked_attention(
        &mut self,
        out: Id,
        q: Id,
        k: Id,
        v: Id,
        rows: usize,
        heads: usize,
        keys: usize,
        spans: &[(usize, usize)],
    ) -> Result<bool> {
        // The latent encoders use a prefix key mask, with no holes for
        // a single unpadded request. The text encoder and RF take their
        // own paths even when a context has the same number of rows.
        let encoder = spans.is_empty();
        if (encoder && (heads != 12 || rows != keys || !self.prefer_encoder_attention()))
            || (!encoder && !self.prefer_masked_attention())
        {
            return Ok(false);
        }
        ensure!(![q, k, v].contains(&out), "masked attention alias");
        let buffers = [
            self.arena.view(out)?,
            self.arena.view(q)?,
            self.arena.view(k)?,
            self.arena.view(v)?,
        ];
        let mut grid = Grid::for_op(
            Op::Attn {
                rows,
                keys,
                heads,
                window: 0,
            },
            buffers.map(|b| b.range as usize),
        )?;
        if encoder {
            grid.shader = ENCODER_K16;
            grid.groups[0] = rows.div_ceil(64) as u32;
        } else if !grid.masked(spans) {
            return Ok(false);
        }
        self.enqueue(grid, buffers)?;
        Ok(true)
    }
    fn prefer_packed_adaln(&self) -> bool {
        self.reference_schedule() && self.pipelines[ADALN] != vk::Pipeline::null()
    }
    fn packed_adaln(
        &mut self,
        out: Id,
        x: Id,
        table: Id,
        rows: usize,
        index: usize,
    ) -> Result<bool> {
        if !self.prefer_packed_adaln() || !(1..=4 * 65535).contains(&rows) {
            return Ok(false);
        }
        ensure!(out != x && out != table, "AdaLN output alias");
        ensure!(index < 72 && index.is_multiple_of(3), "invalid AdaLN index");
        let out = self.arena.view(out)?;
        let x = self.arena.view(x)?;
        let table = self.arena.view(table)?;
        ensure!(
            out.range.min(x.range) >= (rows * 1280 * 4) as u64 && table.range >= 72 * 1280 * 4,
            "undersized AdaLN tensor"
        );
        let mut constants = [0; 12];
        constants[..3].copy_from_slice(&[rows as u32, 1280, index as u32]);
        self.enqueue(
            Grid {
                shader: ADALN,
                groups: [rows.div_ceil(4) as u32, 1, 1],
                constants,
            },
            [out, x, table, table],
        )?;
        Ok(true)
    }
    fn joint_attention_limit(&self) -> usize {
        self.joint_limit
    }
    fn prefer_joint_attention(&self) -> bool {
        self.reference_schedule() && self.pipelines[JOINT] != vk::Pipeline::null()
    }
    fn prefer_joint_attention_rows(&self, rows: usize) -> bool {
        self.prefer_joint_attention() && (rows <= self.joint_limit || self.use_long_joint(rows))
    }
    fn prefer_packed_attention(&self) -> bool {
        self.reference_schedule()
            && [ATTN_INPUT, ATTN_PROJ, ATTN_NORM, ATTN_GATE]
                .iter()
                .all(|&i| self.pipelines[i] != vk::Pipeline::null())
    }
    fn packed_attention(
        &mut self,
        out: Id,
        x: Id,
        weights: [Id; 6],
        branches: &[Vec<(Id, Id, usize)>],
        rows: usize,
        start: usize,
    ) -> Result<bool> {
        if !self.prefer_packed_attention() {
            return Ok(false);
        }
        self.packed_branches(out, x, weights, branches, rows, start)
    }
    fn joint_attention(
        &mut self,
        out: Id,
        q: Id,
        k: Id,
        v: Id,
        ctx: &[(Id, Id, usize)],
        rows: usize,
        row_offset: usize,
        start: usize,
    ) -> Result<bool> {
        if !self.prefer_joint_attention() || rows == 0 || start.saturating_add(rows) > 8192 {
            return Ok(false);
        }
        let keys = ctx
            .iter()
            .fold(rows, |acc, &(_, _, n)| acc.saturating_add(n));
        if rows > MLP_BYTES / (1280 * 2) || keys > (MLP_BYTES / (1280 * 2) - rows) / 2 {
            return Ok(false);
        }
        let register = self.use_long_joint(rows) && keys <= 2048;
        if self.use_long_joint(rows) && !register && rows > self.joint_limit {
            return Ok(false);
        }
        let end = rows
            .checked_add(row_offset)
            .context("invalid CFG row offset")?;
        ensure!(end <= u32::MAX as usize / 1280, "CFG shader index overflow");
        let view = |id, n| -> Result<_> {
            let v = self.arena.view(id)?;
            ensure!(v.range >= (n * 1280 * 4) as u64, "undersized CFG tensor");
            Ok(v)
        };
        let output = view(out, end)?;
        ensure!(![q, k, v].contains(&out), "CFG output alias");
        let (q, k, v) = (view(q, end)?, view(k, end)?, view(v, end)?);
        // Use the same descriptor base for every scratch read/write so
        // graph scheduling sees partial writes and invalidates PACK_ROWS.
        let Some(scratch) = self.packed_buffer()? else {
            return Ok(false);
        };
        self.enqueue(
            Grid::element(&[
                13,
                rows * 640,
                rows,
                keys,
                start,
                row_offset,
                0,
                register as usize,
            ])?,
            [scratch, q, k, v],
        )?;
        let mut offset = rows;
        for &(key, value, n) in ctx {
            if n == 0 {
                continue;
            }
            ensure!(out != key && out != value, "CFG context alias");
            let (key, value) = (self.arena.view(key)?, self.arena.view(value)?);
            ensure!(
                key.range.min(value.range) >= (n * 1280 * 4) as u64,
                "undersized CFG context"
            );
            self.enqueue(
                Grid::element(&[13, n * 640, rows, keys, 0, 0, offset, register as usize])?,
                [scratch, key, key, value],
            )?;
            offset += n;
        }
        let mut constants = [0; 12];
        constants[..5].copy_from_slice(&[rows as u32, keys as u32, 20, 0, row_offset as u32]);
        constants[5] = u32::from(register);
        self.enqueue(
            Grid {
                shader: if register { ATTN_KV } else { JOINT },
                groups: [rows.div_ceil(64) as u32, 20, 1],
                constants,
            },
            [output, scratch, scratch, scratch],
        )?;
        Ok(true)
    }
    fn packed_mlp_min_rows(&self) -> usize {
        if self.pack_gate
            && self.short_mlp
            && self.pipelines[SHORT_GATE] != vk::Pipeline::null()
            && self.pipelines[SHORT_DOWN] != vk::Pipeline::null()
        {
            16
        } else {
            289
        }
    }
    fn packed_mlp_max_rows(&self) -> usize {
        if self.cta_gate && self.cta_down {
            4500
        } else {
            3000
        }
    }
    fn prefer_short_mlp(&self) -> bool {
        self.short_mlp && self.prefer_packed_mlp()
    }
    fn prefer_packed_mlp(&self) -> bool {
        self.reference_schedule()
            && (!self.pack_gate || self.pipelines[PACK_ROWS] != vk::Pipeline::null())
            && self.pipelines[MLP_GATE] != vk::Pipeline::null()
            && self.pipelines[MLP_DOWN] != vk::Pipeline::null()
    }
    fn prefer_tiled_weight(&self, m: usize, n: usize, k: usize) -> bool {
        (16..=225).contains(&m)
            && self.reference_schedule()
            && self.pipelines[PACK_ROWS] != vk::Pipeline::null()
            && match (n, k) {
                (1280, 1280) => {
                    self.round_linear
                        && [SHORT_PROJ, TILED_PROJ, PROJECTION]
                            .iter()
                            .all(|&i| self.pipelines[i] != vk::Pipeline::null())
                }
                (3680, 1280) => {
                    self.prefer_packed_mlp()
                        && self.packed_mlp_min_rows() == 16
                        && self.pipelines[TILED_GATE] != vk::Pipeline::null()
                }
                // A K8 split can start in the middle of a stored K16 fragment.
                (1280, 3680) => {
                    self.pipelines[TILED_DOWN] != vk::Pipeline::null()
                        && self.projection_interval(m, n, k).is_multiple_of(16)
                        && self.prefer_tiled_weight(m, 3680, 1280)
                }
                _ => false,
            }
    }
    fn pack_tiled_weight(&mut self, out: Id, src: Id, n: usize, k: usize) -> Result<()> {
        ensure!(
            out != src && self.prefer_tiled_weight(16, n, k),
            "invalid tiled pack"
        );
        let a = self.arena.view(src)?;
        let y = self.arena.view(out)?;
        let mut grid = Grid::for_op(
            Op::Pack { len: n * k },
            [y.range as usize, a.range as usize, 0, 0],
        )?;
        grid.constants[7] = (k / 2) as u32;
        self.enqueue(grid, [y, a, a, a])
    }
    fn repack_tiled_weight(
        &mut self,
        out: Id,
        src: Id,
        n: usize,
        k: usize,
        to_tiled: bool,
    ) -> Result<()> {
        ensure!(
            out != src && self.prefer_tiled_weight(16, n, k),
            "invalid packed weight conversion"
        );
        let a = self.arena.view(src)?;
        let y = self.arena.view(out)?;
        ensure!(
            a.range.min(y.range) >= (n * k * 2) as u64,
            "undersized packed weight buffer"
        );
        let grid = Grid::element(&[15, n * k / 8, k / 8, to_tiled as usize])?;
        // Both caches stay live. Record the conversion only on the primary.
        // If the output once served as scratch in this capture, a replay
        // could clobber it before the first read. Invalidate as for upload.
        let capture = self.capture.take().filter(|nodes| {
            !nodes.iter().any(|node| {
                node.buffers
                    .iter()
                    .any(|b| b.buffer == y.buffer && b.offset == y.offset)
            })
        });
        self.enqueue(grid, [y, a, a, a])?;
        self.capture = capture;
        Ok(())
    }
    fn tiled_projection(&mut self, out: Id, x: Id, weight: Id, m: usize) -> Result<bool> {
        if !self.prefer_tiled_weight(m, 1280, 1280) {
            return Ok(false);
        }
        ensure!(out != x && out != weight, "projection output alias");
        let [y, a, b] = [
            self.arena.view(out)?,
            self.arena.view(x)?,
            self.arena.view(weight)?,
        ];
        let mut grid = Grid::for_op(
            Op::Linear {
                m,
                n: 1280,
                k: 1280,
                bf16: true,
            },
            [y.range as usize, a.range as usize, b.range as usize, 0],
        )?;
        let Some(packed) = self.packed_buffer()? else {
            return Ok(false);
        };
        let tiles = m.div_ceil(32) as u32;
        grid.constants[11] = 1;
        self.enqueue(
            Grid {
                shader: PACK_ROWS,
                groups: [tiles * 40, 1, 1],
                constants: grid.constants,
            },
            [packed, a, a, a],
        )?;
        grid.shader = TILED_PROJ;
        grid.groups = [40, tiles, 1];
        grid.constants[7] = self.projection_interval(m, 1280, 1280) as u32;
        self.enqueue(grid, [y, packed, b, a])?;
        Ok(true)
    }
    fn tiled_mlp(&mut self, out: Id, x: Id, weights: [Id; 3], rows: usize) -> Result<bool> {
        if !self.prefer_tiled_weight(rows, 3680, 1280) {
            return Ok(false);
        }
        self.dispatch_mlp(out, x, weights, rows, true)
    }
    fn packed_mlp(&mut self, out: Id, x: Id, weights: [Id; 3], rows: usize) -> Result<bool> {
        self.dispatch_mlp(out, x, weights, rows, false)
    }
    fn decoder_fp16_ready(&self) -> bool {
        self.pipelines[VAE_RES1] != vk::Pipeline::null()
    }
    fn set_decoder_fp16(&mut self, enabled: bool) -> Result<()> {
        if enabled && self.pipelines[VAE_RES1] == vk::Pipeline::null() {
            ensure!(
                self.reference_schedule()
                    && unsafe {
                        super::coop::has_shape(
                            &self._instance,
                            self.adapter.gpu,
                            vk::ComponentTypeKHR::FLOAT16,
                        )
                    },
                "Vulkan VAE requires validated BF16 preset and FP16 16x16x16 cooperative matrices"
            );
            for (id, mode) in [
                (super::dispatch::VAE_PACK, 0),
                (VAE7, 0),
                (
                    VAE_RES7,
                    if option("IRO_VULKAN_SNAKE", false) {
                        2
                    } else {
                        1
                    },
                ),
                (VAE_LINEAR, 0),
                (VAE_RES1, 1),
            ] {
                ensure!(!SHADERS[id].is_empty(), "FP16 decoder shaders unavailable");
                if self.pipelines[id] == vk::Pipeline::null() {
                    self.pipelines[id] = unsafe { self.create_pipeline(SHADERS[id], mode)? };
                }
            }
        }
        self.vae = enabled;
        Ok(())
    }
    fn group_modulations(&self) -> bool {
        self.reference_schedule() && self.group_modulations
    }
    fn modulation_gemv(&mut self, op: Op, [out, a, b, c]: [Id; 4]) -> Result<()> {
        let Op::Linear {
            m,
            n,
            k,
            bf16: true,
        } = op
        else {
            anyhow::bail!("invalid modulation")
        };
        ensure!(
            self.group_modulations()
                && (1..=128).contains(&m)
                && matches!((n, k), (1280, 192) | (192, 1280)),
            "invalid modulation shape"
        );
        let mut buffers = [
            self.arena.view(out)?,
            self.arena.view(a)?,
            self.arena.view(b)?,
            self.arena.view(a)?,
        ];
        if c != 0 {
            buffers[3] = self.arena.view(c)?;
        }
        let mut bytes = buffers.map(|v| v.range as usize);
        if c == 0 {
            bytes[3] = 0;
        }
        let mut grid = Grid::for_op(op, bytes)?;
        grid.shader = super::dispatch::GEMV;
        grid.groups = [(n / 4) as u32, m as u32, 1];
        grid.constants[5] = 1;
        grid.constants[7] = self.gemv_mode(n, k);
        grid.constants[8] = 1;
        self.enqueue(grid, buffers)
    }
    fn reference_schedule(&self) -> bool {
        self.reference_rf && self.round_linear && !self.fp16
    }
    fn set_fp16(&mut self) -> Result<()> {
        ensure!(
            self.arena.is_empty(),
            "set precision before allocating Vulkan weights"
        );
        self.fp16 = true;
        self.round_linear = true;
        Ok(())
    }
    fn mixed_dtype(&self) -> &'static str {
        if self.fp16 {
            "fp16"
        } else {
            "bf16"
        }
    }
    fn normal(&mut self, out: Id, len: usize, seed: u64, offset: u32) -> Result<()> {
        let y = self.arena.view(out)?;
        ensure!(len <= y.range as usize / 4, "undersized noise buffer");
        self.enqueue(
            Grid::element(&[
                10,
                len,
                seed as u32 as usize,
                (seed >> 32) as usize,
                offset as usize,
            ])?,
            [y; 4],
        )
    }
    fn timestep(&mut self, out: Id, t: Id, rows: usize) -> Result<()> {
        let y = self.arena.view(out)?;
        let x = self.arena.view(t)?;
        ensure!(
            rows <= y.range as usize / (512 * 4) && rows <= x.range as usize / 4,
            "undersized timestep buffer"
        );
        let accurate = option("IRO_VULKAN_TIME", self.reference_schedule());
        self.enqueue(
            Grid::element(&[11, rows * 256, accurate as usize])?,
            [y, x, x, x],
        )
    }
    fn conv7(
        &mut self,
        out: Id,
        x: Id,
        w: Id,
        b: Id,
        rows: usize,
        channels: usize,
        dilation: usize,
    ) -> Result<bool> {
        if !matches!(channels, 96 | 192 | 384 | 768)
            || !matches!(dilation, 1 | 3 | 9)
            || std::env::var_os("IRO_VULKAN_NO_CONV7").is_some()
        {
            return Ok(false);
        }
        let views = [
            self.arena.view(out)?,
            self.arena.view(x)?,
            self.arena.view(w)?,
            self.arena.view(b)?,
        ];
        let bytes = rows.checked_mul(channels * 4).context("conv7 size")? as u64;
        ensure!(
            views[0].range >= bytes
                && views[1].range >= bytes
                && views[2].range >= (channels * channels * 28) as u64
                && views[3].range >= (channels * 4) as u64,
            "undersized conv7 buffer"
        );
        if self.xe_conv && rows > 0 && bytes <= XE_BYTES as u64 {
            let stride = rows.next_multiple_of(64) + 64;
            if stride * channels * 4 <= XE_BYTES {
                if let Some(packed) = self.packed_buffer()? {
                    let mut conv = Grid::conv7(rows, channels, dilation, true)?;
                    conv.shader = CONV_XE;
                    conv.groups[0] = (channels / 32) as u32;
                    conv.constants[3] = stride as u32;
                    let pack = Grid {
                        shader: CONV_PACK,
                        groups: [(channels / 16) as u32, (stride / 16) as u32, 1],
                        constants: conv.constants,
                    };
                    self.enqueue(pack, [packed, views[1], views[1], views[1]])?;
                    self.enqueue(conv, [views[0], packed, views[2], views[3]])?;
                    return Ok(true);
                }
            }
        }
        let wide = self.pipelines[CONV96] != vk::Pipeline::null();
        let mut grid = Grid::conv7(rows, channels, dilation, wide)?;
        let mut views = views;
        if self.vae {
            views[2] = self.pack_vae7(views[2], channels, false)?;
            grid.vae(VAE7);
        }
        self.enqueue(grid, views)?;
        Ok(true)
    }
    fn residual7(
        &mut self,
        out: Id,
        temp: Id,
        x: Id,
        weights: [Id; 6],
        rows: usize,
        channels: usize,
        dilation: usize,
    ) -> Result<bool> {
        self.residual([out, temp, x], weights, rows, channels, dilation)
    }
    fn conv7_mono(&mut self, out: Id, x: Id, w: Id, b: Id, rows: usize) -> Result<bool> {
        if self.pipelines[MONO] == vk::Pipeline::null() {
            return Ok(false);
        }
        let buffers = [
            self.arena.view(out)?,
            self.arena.view(x)?,
            self.arena.view(w)?,
            self.arena.view(b)?,
        ];
        let size = rows.checked_mul(96 * 4).context("mono7 size")? as u64;
        ensure!(
            buffers[0].range >= size / 96
                && buffers[1].range >= size
                && buffers[2].range >= 96 * 7 * 4
                && buffers[3].range >= 4,
            "undersized mono7 buffer"
        );
        self.enqueue(Grid::mono(rows)?, buffers)?;
        Ok(true)
    }
    fn driver_memory(&self) -> Option<(usize, usize)> {
        self.adapter.budget(&self._instance)
    }
    fn graph_abort(&mut self) {
        self.capture = None;
    }
    fn graph_begin(&mut self) {
        // Primary commands may still refer to the outgoing graph.
        if let Some(old) = self.graph.take() {
            if self.pending > 0 {
                self.retired.push(old);
            }
        }
        self.capture = Some(Vec::with_capacity(BATCH));
    }
    fn graph_end(&mut self) -> Result<()> {
        if let Some(nodes) = self.capture.take().filter(|x| !x.is_empty()) {
            let start = self.profile.as_ref().map(|_| std::time::Instant::now());
            match Replay::build(self, nodes) {
                Ok(graph) => {
                    if let (Some(p), Some(start)) = (&mut self.profile, start) {
                        p.sets += graph.dispatches;
                        p.record_time += start.elapsed();
                        p.captures += 1;
                    }
                    self.graph = Some(graph);
                }
                Err(e) => eprintln!("Vulkan replay disabled for this interval: {e}"),
            }
        }
        Ok(())
    }
    fn graph_replay(&mut self) -> Result<bool> {
        let Some(cmd) = self.graph.as_ref().map(|g| g.cmd) else {
            return Ok(false);
        };
        // Keep submissions bounded for WDDM and avoid accumulating many
        // secondary command buffers in a single driver batch.
        if self.replays >= self.replay_batch {
            self.sync()?;
        }
        self.record()?;
        unsafe {
            self.dev.cmd_execute_commands(self.cmd, &[cmd]);
            if let Some(p) = &mut self.profile {
                let graph = self.graph.as_ref().unwrap();
                p.dispatches += graph.dispatches;
                p.barriers += graph.barriers;
                p.copy += graph.copy_bytes;
                p.replays += 1;
                p.end(&self.dev, self.cmd, "replay".into());
            }
        }
        self.replays += 1;
        if self.profile.as_ref().is_some_and(|p| p.nodes) {
            self.sync()?;
            unsafe {
                self.profile
                    .as_mut()
                    .unwrap()
                    .collect_nodes(&self.dev, &self.graph.as_ref().unwrap().labels)?;
            }
        }
        Ok(true)
    }
    fn set_bf16(&mut self, enabled: bool) {
        self.round_linear = enabled;
    }
    fn linear_round_fused(&self) -> bool {
        self.round_linear
    }
    fn alloc(&mut self, bytes: usize) -> Result<Id> {
        self.arena.alloc(&self.dev, &self.adapter, bytes)
    }
    fn free(&mut self, id: Id) -> Result<()> {
        self.sync()?;
        self.capture = None;
        self.graph = None;
        self.arena.free(id)
    }
    fn prefer_modulate(&self) -> bool {
        option("IRO_VULKAN_MODULATE", self.prefer_packed_adaln())
    }
    fn prefer_compact_tail(&self) -> bool {
        self.adapter.nvidia32
    }
    fn prefer_trim_stage2(&self) -> bool {
        self.ada_rf() && self.reference_schedule() && !self.vae
    }
    fn prefer_residual7(&self) -> bool {
        self.reference_schedule()
            && self.pipelines[RES7] != vk::Pipeline::null()
            && self.pipelines[RES1] != vk::Pipeline::null()
            && std::env::var_os("IRO_VULKAN_NO_CONV7").is_none()
    }
    fn reuse_residual7_output(&self, rows: usize, channels: usize) -> bool {
        self.prefer_residual7()
            && self.capture.is_none()
            && rows > 1
            && matches!(channels, 96 | 192)
            && self.mlp_scratch.is_some()
            && option("IRO_VULKAN_RESIDUAL_TILES", false)
    }
    fn max_buffer_bytes(&self) -> usize {
        self.adapter.props.limits.max_storage_buffer_range as usize
    }
    fn upload_at(&mut self, id: Id, offset: usize, data: &[u8]) -> Result<()> {
        self.capture = None;
        let dst = self.arena.view(id)?;
        ensure!(
            offset as u64 <= dst.range && data.len() as u64 <= dst.range - offset as u64,
            "upload exceeds tensor"
        );
        for (i, chunk) in data.chunks(STAGE as usize).enumerate() {
            let size = chunk.len() as u64;
            if self.cursor + size > STAGE {
                self.sync()?;
            }
            self.record()?;
            unsafe {
                ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    self.mapped.add(self.cursor as usize),
                    chunk.len(),
                );
                let region = vk::BufferCopy::default()
                    .src_offset(self.cursor)
                    .dst_offset(dst.offset + offset as u64 + i as u64 * STAGE)
                    .size(size);
                self.dev.cmd_copy_buffer(
                    self.cmd,
                    self.staging.as_ref().unwrap().raw,
                    dst.buffer,
                    &[region],
                );
                if let Some(p) = &mut self.profile {
                    p.h2d += size;
                    p.end(&self.dev, self.cmd, "h2d".into());
                }
            }
            self.cursor += size.next_multiple_of(4);
        }
        Ok(())
    }
    fn download(&mut self, id: Id, data: &mut [u8]) -> Result<()> {
        self.capture = None;
        let src = self.arena.view(id)?;
        ensure!(data.len() as u64 <= src.range, "download exceeds tensor");
        for (i, chunk) in data.chunks_mut(STAGE as usize).enumerate() {
            self.record()?;
            unsafe {
                let region = vk::BufferCopy::default()
                    .src_offset(src.offset + i as u64 * STAGE)
                    .size(chunk.len() as u64);
                self.dev.cmd_copy_buffer(
                    self.cmd,
                    src.buffer,
                    self.staging.as_ref().unwrap().raw,
                    &[region],
                );
                if let Some(p) = &mut self.profile {
                    p.d2h += chunk.len() as u64;
                    p.barriers += 1;
                    p.end(&self.dev, self.cmd, "d2h".into());
                }
                self.dev.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)],
                    &[],
                    &[],
                );
                self.sync()?;
                ptr::copy_nonoverlapping(self.mapped, chunk.as_mut_ptr(), chunk.len());
            }
        }
        Ok(())
    }
    fn run(&mut self, op: Op, out: Id, a: Id, b: Id, c: Id) -> Result<()> {
        let mut buffers = [self.arena.view(a)?; 4];
        buffers[0] = self.arena.view(out)?;
        if b != 0 {
            buffers[2] = self.arena.view(b)?;
        }
        if c != 0 {
            buffers[3] = self.arena.view(c)?;
        }
        let mut bytes = buffers.map(|v| v.range as usize);
        if b == 0 {
            bytes[2] = 0;
        }
        if c == 0 {
            bytes[3] = 0;
        }
        let mut grid = Grid::for_op(op, bytes)?;
        grid.constants[9] = self.fp16 as u32;
        if self.reference_schedule() && self.pipelines[UP96] != vk::Pipeline::null() {
            grid.specialize_upsample();
        }
        if self.vae && grid.specialize_vae_linear() {
            return self.enqueue(grid, buffers);
        }
        if self.pipelines[LAYER768] != vk::Pipeline::null()
            && self.round_linear
            && !self.fp16
            && b != 0
            && matches!(
                op,
                Op::Norm {
                    d: 768,
                    layer: true,
                    groups: 1,
                    ..
                }
            )
        {
            grid.shader = LAYER768;
        }
        if self.norm64
            && b != 0
            && matches!(
                op,
                Op::Norm {
                    d: 64,
                    layer: false,
                    ..
                }
            )
        {
            grid.shader = NORM64;
            grid.groups[0] = grid.groups[0].div_ceil(4);
        }
        if self.pipelines[RMS1280] != vk::Pipeline::null() && self.round_linear && !self.fp16 {
            match op {
                Op::Norm {
                    d: 512 | 1280,
                    layer: false,
                    groups: 1,
                    ..
                } if b != 0 => {
                    grid.shader = RMS1280;
                    grid.groups[0] = grid.groups[0].div_ceil(4);
                }
                Op::Map {
                    d: 1280, kind: 8, ..
                }
                | Op::Modulate { gated: false, .. } => {
                    grid.constants[7] = 1;
                }
                _ => {}
            }
        }
        if let Op::Attn {
            rows,
            heads,
            window,
            ..
        } = op
        {
            if self.efficient && self.round_linear && !self.fp16 {
                grid.shader = EFFICIENT;
                grid.groups[0] = rows.div_ceil(64) as u32;
                let keys = grid.constants[1] as usize;
                if heads == 20
                    && (1024..=1500).contains(&rows)
                    && (1..=2048).contains(&keys)
                    && self.pipelines[PACK_KV] != vk::Pipeline::null()
                    && self.pipelines[ATTN_KV] != vk::Pipeline::null()
                {
                    if let Some(tmp) = self
                        .packed_buffer()?
                        .filter(|v| v.range >= (keys * 1280 * 4) as u64)
                    {
                        let pack = Grid {
                            shader: PACK_KV,
                            groups: [keys as u32 * 5, 1, 1],
                            constants: grid.constants,
                        };
                        self.enqueue(pack, [tmp, buffers[2], buffers[3], buffers[3]])?;
                        grid.shader = ATTN_KV;
                        buffers[2] = tmp;
                        buffers[3] = tmp;
                    }
                }
            } else if self.pipelines[ATTN_XE] != vk::Pipeline::null()
                && self.round_linear
                && !self.fp16
                && (250..=1500).contains(&rows)
                && heads == 20
                && window == 0
            {
                grid.shader = ATTN_XE;
                grid.groups[0] = rows.div_ceil(32) as u32;
            } else if self.adapter.shuffle {
                grid.shader = SHUFFLE;
                grid.groups[0] = rows.div_ceil(32) as u32;
            }
        }
        if self.dit_rope
            && self.round_linear
            && !self.fp16
            && matches!(
                op,
                Op::Rope {
                    split: false,
                    theta: 10000.,
                    ..
                }
            )
        {
            grid.constants[11] = 1;
        }
        if self.legacy_gelu
            && self.round_linear
            && !self.fp16
            && matches!(op, Op::Map { kind: 4, .. })
        {
            grid.constants[11] = 1;
        }
        if matches!(
            op,
            Op::Map { .. } | Op::Rope { split: true, .. } | Op::Modulate { .. }
        ) {
            grid.constants[8] = self.round_linear as u32;
        }
        if let Op::Linear {
            m,
            n,
            k,
            bf16: true,
        } = op
        {
            grid.constants[5] = self.round_linear as u32;
            if self.reference_schedule()
                && self.pipelines[PREFIX] != vk::Pipeline::null()
                && grid.specialize_prefix()
            {
                return self.enqueue(grid, buffers);
            }
            if self.reference_schedule()
                && n == 1280
                && k == 1280
                && c == 0
                && (self.projection_interval(m, n, k) == 0
                    || self.pipelines[SHORT_PROJ] != vk::Pipeline::null())
                && (((16..=288).contains(&m) && self.pipelines[SHORT_PROJ] != vk::Pipeline::null())
                    || (1024..=3000).contains(&m)
                    || (self.short_mlp && (289..1024).contains(&m))
                    || ((3001..=4500).contains(&m)
                        && self.cta_projection
                        && self.prefer_packed_mlp()))
                && self.pipelines[PACK_ROWS] != vk::Pipeline::null()
                && self.pipelines[PROJECTION] != vk::Pipeline::null()
            {
                if let Some(packed) = self.packed_buffer()? {
                    // Each 32-row tile has exactly 40 groups of 128x8 values.
                    let tiles = m.div_ceil(32) as u32;
                    let pack = Grid {
                        shader: PACK_ROWS,
                        groups: [tiles * 40, 1, 1],
                        constants: grid.constants,
                    };
                    self.enqueue(pack, [packed, buffers[1], buffers[1], buffers[1]])?;
                    if m <= 288
                        || (self.use_mid_projection(m, SHORT_PROJ) && self.cta_projection)
                        || self.projection_interval(m, n, k) != 0
                    {
                        grid.shader = SHORT_PROJ;
                        grid.groups = [1280 / 32, tiles, 1];
                        grid.constants[7] = self.projection_interval(m, n, k) as u32;
                        buffers[1] = packed;
                        return self.enqueue(grid, buffers);
                    }
                    grid.shader = PROJECTION;
                    grid.groups = if self.cta_projection {
                        [10, m.div_ceil(128) as u32, 1]
                    } else {
                        [1280 / 64, tiles, 1]
                    };
                    buffers[1] = packed;
                    return self.enqueue(grid, buffers);
                }
            }
            if self.round_linear && !self.fp16 && m == 1 {
                grid.constants[7] = self.gemv_mode(n, k);
            }
            // The RF output projection may materialize BF16 before bias.
            // Other biased projections still add the bias to FP32 accumulators.
            let rf_output = c != 0 && self.round_linear && !self.fp16 && n == 32 && k == 1280;
            let short_mma = self.small_mma && self.pipelines.len() > SHADERS.len() + 1;
            let interval = if !short_mma || !self.round_linear || c != 0 {
                0
            } else if self.text_split && n == 768 {
                if ada_text_split(self.ada_rf(), m, n, k) {
                    // In-place split-K rounds only the first partial before addition.
                    grid.constants[8] = 1;
                    k / 2
                } else {
                    super::dispatch::text_interval(m, n, k)
                }
            } else if self.dit_split {
                let (interval, tail) = projection_plan(self.ada_rf(), m, n, k);
                grid.constants[11] = tail;
                interval
            } else {
                0
            };
            let rf_split = self.rf_split
                && rf_output
                && short_mma
                && self.adapter.mma
                && (52..=532).contains(&m);
            grid.constants[6] = ((self.rf_bias && rf_output) || rf_split) as u32;
            if !self.fp16
                && self.adapter.mma
                && m > 1
                && (n % 64 == 0 || (self.mma_tail && n % 16 == 0) || rf_split || interval != 0)
                && k % 16 == 0
                && m.div_ceil(32) <= 65535
            {
                let short = rf_split
                    || interval != 0
                    || grid.constants[11] != 0
                    || (short_mma && m <= 128 && n / 16 <= 65535);
                let (tm, tn) = if short { (16, 16) } else { (32, 64) };
                grid.constants[7] = if rf_split { 192 } else { interval as u32 };
                grid.shader = SHADERS.len() + usize::from(short);
                grid.groups = [n.div_ceil(tn) as u32, m.div_ceil(tm) as u32, 1];
            } else if self.tiled_rf {
                if let Some((pack, projection)) = grid.tiled_rf() {
                    if let Some(packed) = self.packed_buffer()? {
                        self.enqueue(pack, [packed, buffers[1], buffers[1], buffers[1]])?;
                        buffers[1] = packed;
                        grid = projection;
                        if m >= 250 && self.pipelines[RF_K8] != vk::Pipeline::null() {
                            grid.shader = RF_K8;
                        }
                    }
                }
            } else if self.fma_mlp && !self.fp16 {
                grid.specialize_mlp(self.wide_mlp);
            }
        }
        self.enqueue(grid, buffers)
    }
    fn sync(&mut self) -> Result<()> {
        ensure!(!self.failed, "Vulkan submission previously failed");
        if self.pending == 0 {
            return Ok(());
        }
        self.failed = true;
        unsafe {
            let d = &self.dev;
            d.end_command_buffer(self.cmd)?;
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[self.cmd])],
                self.done,
            )?;
            d.wait_for_fences(&[self.done], true, u64::MAX)?;
            if let Some(p) = &mut self.profile {
                p.collect(d, self.pending)?;
            }
            d.reset_fences(&[self.done])?;
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
        }
        self.cursor = 0;
        self.pending = 0;
        self.replays = 0;
        self.retired.clear();
        self.failed = false;
        Ok(())
    }
}

#[test]
#[ignore = "scheduled BF16 Vulkan GPU required"]
fn compare_cached_weight_layouts() -> Result<()> {
    let mut gpu = open_device(0, true)?;
    gpu.set_bf16(true);
    for (n, k) in [(1280, 1280), (3680, 1280), (1280, 3680)] {
        if !gpu.prefer_tiled_weight(16, n, k) {
            continue;
        }
        let len = n * k;
        let src = gpu.alloc(len * 4)?;
        let linear = gpu.alloc(len * 2)?;
        let tiled = gpu.alloc(len * 2)?;
        let out = gpu.alloc(len * 2)?;
        let small = gpu.alloc(16)?;
        gpu.normal(src, len, 47, 0)?;
        gpu.run(Op::Pack { len }, linear, src, 0, 0)?;
        gpu.pack_tiled_weight(tiled, src, n, k)?;
        assert!(gpu.repack_tiled_weight(linear, linear, n, k, true).is_err());
        assert!(gpu.repack_tiled_weight(out, small, n, k, true).is_err());
        assert!(gpu.repack_tiled_weight(small, linear, n, k, true).is_err());
        for (input, expected, to_tiled) in [(linear, tiled, true), (tiled, linear, false)] {
            let mut actual = vec![0; len * 2];
            let mut reference = vec![0; len * 2];
            gpu.graph_begin();
            gpu.run(
                Op::Copy {
                    src: 0,
                    dst: 0,
                    len: 4,
                },
                small,
                src,
                0,
                0,
            )?;
            gpu.repack_tiled_weight(out, input, n, k, to_tiled)?;
            assert!(gpu.capture.as_ref().is_some_and(|nodes| nodes.len() == 1));
            gpu.graph_end()?;
            assert!(gpu.graph_replay()?);
            gpu.download(out, &mut actual)?;
            gpu.download(expected, &mut reference)?;
            ensure!(
                actual == reference,
                "weight repack mismatch {n}x{k}, to_tiled={to_tiled}"
            );
            gpu.graph_begin();
            gpu.run(
                Op::Copy {
                    src: 0,
                    dst: 0,
                    len: 4,
                },
                out,
                small,
                0,
                0,
            )?;
            gpu.repack_tiled_weight(out, input, n, k, to_tiled)?;
            assert!(gpu.capture.is_none());
            gpu.graph_end()?;
            assert!(!gpu.graph_replay()?);
        }
        for id in [src, linear, tiled, out, small] {
            gpu.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "scheduled BF16 Vulkan GPU required"]
fn compare_mid_projection() -> Result<()> {
    let mut gpu = open_device(0, true)?;
    gpu.set_bf16(true);
    if !(gpu.reference_schedule() && gpu.cta_projection && gpu.cta_down && gpu.prefer_short_mlp())
        || [SHORT_PROJ, SHORT_DOWN]
            .iter()
            .any(|&s| gpu.pipelines[s] == vk::Pipeline::null())
    {
        eprintln!("skip compare_mid_projection: both projection paths required");
        return Ok(());
    }
    let tiled = gpu.prefer_tiled_weight(16, 1280, 1280) && gpu.prefer_tiled_weight(16, 3680, 1280);
    let mut tiles = [0; 4];
    let mut weights = [0; 4];
    for (i, id) in weights.iter_mut().enumerate() {
        let len = 1280 * if i == 0 { 1280 } else { 3680 };
        let tmp = gpu.alloc(len * 4)?;
        *id = gpu.alloc(len * 2)?;
        gpu.normal(tmp, len, 47, i as u32)?;
        gpu.run(Op::Pack { len }, *id, tmp, 0, 0)?;
        let k = if i == 3 { 3680 } else { 1280 };
        if tiled && gpu.prefer_tiled_weight(16, len / k, k) {
            tiles[i] = gpu.alloc(len * 2)?;
            gpu.pack_tiled_weight(tiles[i], tmp, len / k, k)?;
        }
        gpu.free(tmp)?;
    }
    let [square, gate, up, down] = weights;
    for m in [
        16, 25, 50, 65, 75, 96, 97, 128, 129, 150, 160, 161, 225, 289, 300, 320, 354, 375, 384,
    ] {
        if m <= 225 && !tiled {
            continue;
        }
        let len = m * 1280;
        let x = gpu.alloc(len * 4)?;
        let out = gpu.alloc(len * 4)?;
        gpu.normal(x, len, 48, m as u32)?;
        for mlp in [false, true] {
            let mut run = |enabled| -> Result<Vec<u32>> {
                gpu.mid_projection = enabled;
                gpu.graph_begin();
                if enabled && m <= 225 {
                    if mlp {
                        let w2 = if gpu.prefer_tiled_weight(m, 1280, 3680) {
                            tiles[3]
                        } else {
                            down
                        };
                        assert!(gpu.tiled_mlp(out, x, [tiles[1], tiles[2], w2], m)?);
                    } else {
                        assert!(gpu.tiled_projection(out, x, tiles[0], m)?);
                    }
                } else if mlp {
                    assert!(gpu.packed_mlp(out, x, [gate, up, down], m)?);
                } else {
                    gpu.run(
                        Op::Linear {
                            m,
                            n: 1280,
                            k: 1280,
                            bf16: true,
                        },
                        out,
                        x,
                        square,
                        0,
                    )?;
                }
                gpu.graph_end()?;
                gpu.upload(out, &vec![0; len * 4])?;
                assert!(gpu.graph_replay()?);
                let mut values = vec![0u32; len];
                gpu.download(out, bytemuck::cast_slice_mut(&mut values))?;
                Ok(values)
            };
            let baseline = run(false)?;
            let actual = run(true)?;
            ensure!(
                baseline == actual,
                "projection mismatch at {m} rows, mlp={mlp}"
            );
        }
        gpu.free(x)?;
        gpu.free(out)?;
    }
    for id in weights
        .into_iter()
        .chain(tiles.into_iter().filter(|&id| id != 0))
    {
        gpu.free(id)?;
    }
    Ok(())
}

#[test]
#[ignore = "scheduled BF16 cooperative matrix device required"]
fn compare_mma_tiles() -> Result<()> {
    let mut gpu = open_device(0, true)?;
    if !gpu.adapter.mma || gpu.pipelines.len() != SHADERS.len() + 2 {
        eprintln!("skip compare_mma_tiles: both BF16 cooperative matrix kernels required");
        return Ok(());
    }
    check_tiles(
        &mut gpu,
        &[
            (25, 1280, 1280),
            (50, 1280, 1280),
            (25, 1280, 3840),
            (25, 3840, 1280),
            (127, 768, 768),
        ],
    )
}

#[test]
#[ignore = "scheduled non-MMA Vulkan device required"]
fn compare_tiled_rf() -> Result<()> {
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut gpu = open_device(index, true)?;
    if !gpu.tiled_rf {
        eprintln!("skip compare_tiled_rf: requires tiled RF");
        return Ok(());
    }

    check_tiles(
        &mut gpu,
        &[
            (50, 1280, 1280),
            (100, 3680, 1280),
            (65, 1280, 3680),
            (250, 1280, 1280),
            (500, 1280, 1280),
            (1500, 3680, 1280),
            (3000, 1280, 3680),
        ],
    )
}

#[cfg(test)]
fn check_tiles(gpu: &mut Vulkan, shapes: &[(usize, usize, usize)]) -> Result<()> {
    let tiled = gpu.tiled_rf;
    for &(m, n, k) in shapes {
        let x = gpu.alloc(m * k * 4)?;
        let w = gpu.alloc(n * k * 4)?;
        let b = gpu.alloc(n * 4)?;
        let packed = gpu.alloc(n * k * 2)?;
        let y = gpu.alloc(m * n * 4)?;
        gpu.normal(x, m * k, 42, 0)?;
        gpu.normal(w, n * k, 42, 1)?;
        gpu.normal(b, n, 42, 2)?;
        gpu.run(Op::Pack { len: n * k }, packed, w, 0, 0)?;
        for rounded in [false, true] {
            gpu.set_bf16(rounded);
            let mut run = |optimized| -> Result<Vec<f32>> {
                if tiled {
                    gpu.tiled_rf = optimized;
                } else {
                    gpu.small_mma = optimized;
                }
                gpu.run(
                    Op::Linear {
                        m,
                        n,
                        k,
                        bf16: true,
                    },
                    y,
                    x,
                    packed,
                    b,
                )?;
                let mut values = vec![0f32; m * n];
                gpu.download(y, bytemuck::cast_slice_mut(&mut values))?;
                ensure!(values.iter().all(|v| v.is_finite()), "nonfinite matmul");
                Ok(values)
            };
            let old = run(false)?;
            let new = run(true)?;
            let mismatch = old
                .iter()
                .zip(&new)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "{m}x{n}x{k}, rounded={rounded}, different={mismatch}/{}",
                old.len()
            );
            assert_eq!(mismatch, 0);
        }
        for id in [x, w, b, packed, y] {
            gpu.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "scheduled 32-lane shuffle Vulkan GPU required"]
fn compare_norm64() -> Result<()> {
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut gpu = open_device(index, true)?;
    if !gpu.norm64 {
        eprintln!("skip compare_norm64: requires enabled shuffle kernel");
        return Ok(());
    }
    for rows in [1, 27, 3540, 30000, 65537] {
        let len = rows * 64;
        let x = gpu.alloc(len * 4)?;
        let b = gpu.alloc(20 * 64 * 4)?;
        let y = gpu.alloc(len * 4)?;
        let rounded = gpu.alloc(len * 4)?;
        gpu.normal(x, len, 42, 0)?;
        gpu.normal(b, 20 * 64, 42, 1)?;
        let norm = Op::Norm {
            rows,
            d: 64,
            groups: 20,
            layer: false,
        };
        let convert = Op::Map {
            len,
            d: len,
            kind: 11,
            scale: 1.,
        };
        let mut run = |optimized: bool| -> Result<(Vec<u32>, Vec<u32>)> {
            gpu.norm64 = optimized;
            gpu.graph_begin();
            gpu.run(norm, y, x, b, 0)?;
            gpu.run(convert, rounded, y, 0, 0)?;
            gpu.graph_end()?;
            // Change inputs to check that both graph outputs are written.
            gpu.normal(x, len, 42, 2)?;
            ensure!(gpu.graph_replay()?, "norm64 graph failed");
            let mut raw = vec![0u32; len];
            let mut low = vec![0u32; len];
            gpu.download(y, bytemuck::cast_slice_mut(&mut raw))?;
            gpu.download(rounded, bytemuck::cast_slice_mut(&mut low))?;
            gpu.normal(x, len, 42, 0)?;
            Ok((raw, low))
        };
        let (raw, low) = run(false)?;
        let (new, rounded_new) = run(true)?;
        for (old, new) in [(&raw, &new), (&low, &rounded_new)] {
            for (i, (&a, &b)) in old.iter().zip(new).enumerate() {
                assert!(f32::from_bits(a).is_finite());
                assert_eq!(a, b, "norm64 rows={rows}, i={i}");
            }
        }
        let mut samples = [Vec::new(), Vec::new()];
        for iteration in 0..8 {
            for index in [iteration % 2, 1 - iteration % 2] {
                gpu.norm64 = index == 1;
                let start = std::time::Instant::now();
                for _ in 0..16 {
                    gpu.run(norm, y, x, b, 0)?;
                }
                gpu.sync()?;
                if iteration > 0 {
                    samples[index].push(start.elapsed().as_secs_f64() * 1e6 / 16.);
                }
            }
        }
        let [old, new] = samples.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[3]
        });
        println!("norm64 rows={rows} exact replay; median_us shared={old:.3} shuffle={new:.3}");
        for id in [x, b, y, rounded] {
            gpu.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "scheduled Intel Vulkan device required"]
fn compare_xe_attention() -> Result<()> {
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut gpu = open_device(index, true)?;
    if !gpu.adapter.raptor || !option("IRO_VULKAN_XE_LONG", true) {
        return Ok(());
    }
    ensure!(
        gpu.pipelines[ATTN_XE] != vk::Pipeline::null()
            && gpu.pipelines[RF_K8] != vk::Pipeline::null(),
        "Intel long pipelines unavailable"
    );
    gpu.set_bf16(true);
    for (rows, keys) in [
        (250, 250),
        (250, 257),
        (256, 272),
        (1500, 1500),
        (1500, 1610),
    ] {
        let op = Op::Attn {
            rows,
            keys,
            heads: 20,
            window: 0,
        };
        let sizes = [rows * 1280, rows * 1280, keys * 1280, keys * 1280];
        let mut ids = [0; 4];
        for (i, len) in sizes.into_iter().enumerate() {
            ids[i] = gpu.alloc(len * 4)?;
            gpu.normal(ids[i], len, 42, i as u32)?;
        }
        let [out, q, k, v] = ids;
        let mut expected = vec![0u32; sizes[0]];
        let mut actual = vec![0u32; sizes[0]];
        // Unrounded outputs catch differences hidden by the following BF16 map.
        let original = Grid::for_op(op, sizes.map(|n| n * 4))?;
        let views = [
            gpu.arena.view(out)?,
            gpu.arena.view(q)?,
            gpu.arena.view(k)?,
            gpu.arena.view(v)?,
        ];
        gpu.enqueue(original, views)?;
        gpu.download(out, bytemuck::cast_slice_mut(&mut expected))?;
        gpu.graph_begin();
        gpu.run(op, out, q, k, v)?;
        gpu.graph_end()?;
        gpu.normal(out, sizes[0], 7, 3)?;
        ensure!(gpu.graph_replay()?, "attention replay failed");
        gpu.download(out, bytemuck::cast_slice_mut(&mut actual))?;
        ensure!(
            actual.iter().all(|&v| f32::from_bits(v).is_finite()) && actual == expected,
            "attention mismatch {rows}x{keys}"
        );
        println!("exact FP32 attention {rows}x{keys}x20");
        for id in ids {
            gpu.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "scheduled padded BF16 Vulkan attention required"]
fn compare_attention_pairs() -> Result<()> {
    let mut gpu = open_device(0, true)?;
    gpu.set_bf16(true);
    if !gpu.reference_schedule()
        || !gpu.efficient
        || !gpu.split_k
        || gpu.adapter.props.limits.max_compute_shared_memory_size < 44288
    {
        eprintln!("skip compare_attention_pairs: requires padded attention");
        return Ok(());
    }
    // Use the same packed inputs, device and driver for both specializations.
    let first = gpu.pipelines.len();
    for mode in [6, 8] {
        let pipeline = unsafe { gpu.create_pipeline(SHADERS[EFFICIENT], mode)? };
        gpu.pipelines.push(pipeline);
    }
    for (rows, keys, window) in [
        (1usize, 1, 0),
        (63, 65, 1),
        (64, 64, 64),
        (65, 127, 32),
        (127, 128, 64),
        (177, 191, 0),
        (1024, 1, 0),
        (1024, 1024, 0),
        (1025, 1025, 0),
        (1024, 1031, 32),
        (1500, 1514, 0),
        (1500, 1610, 0),
        (1500, 1624, 0),
        (1500, 2048, 0),
    ] {
        let sizes = [rows * 1280, rows * 1280, keys * 1280, keys * 1280];
        let mut ids = [0; 4];
        for (i, len) in sizes.into_iter().enumerate() {
            ids[i] = gpu.alloc(len * 4)?;
            gpu.normal(ids[i], len, 53, i as u32)?;
        }
        let [out, q, k, v] = ids;
        let views = [
            gpu.arena.view(out)?,
            gpu.arena.view(q)?,
            gpu.arena.view(k)?,
            gpu.arena.view(v)?,
        ];
        let op = Op::Attn {
            rows,
            keys,
            heads: 20,
            window,
        };
        let mut run = |shader| -> Result<Vec<u32>> {
            let mut grid = Grid::for_op(op, sizes.map(|n| n * 4))?;
            grid.shader = shader;
            grid.groups[0] = rows.div_ceil(64) as u32;
            gpu.normal(out, sizes[0], 54, shader as u32)?;
            gpu.enqueue(grid, views)?;
            let mut values = vec![0u32; sizes[0]];
            gpu.download(out, bytemuck::cast_slice_mut(&mut values))?;
            Ok(values)
        };
        let expected = run(first)?;
        let actual = run(first + 1)?;
        ensure!(
            actual == expected && actual.iter().all(|&x| f32::from_bits(x).is_finite()),
            "attention mismatch for {rows}x{keys} window {window}"
        );
        if rows >= 1024 && gpu.pipelines[ATTN_KV] != vk::Pipeline::null() {
            gpu.graph_begin();
            gpu.run(op, out, q, k, v)?;
            gpu.graph_end()?;
            gpu.normal(out, sizes[0], 55, 0)?;
            ensure!(gpu.graph_replay()?, "packed KV replay failed");
            let mut packed = vec![0u32; sizes[0]];
            gpu.download(out, bytemuck::cast_slice_mut(&mut packed))?;
            ensure!(
                packed == expected,
                "packed KV mismatch for {rows}x{keys} window {window}"
            );
        }
        for id in ids {
            gpu.free(id)?;
        }
    }
    Ok(())
}
