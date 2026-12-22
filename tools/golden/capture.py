"""Development only. Run via the reference distribution's build_venv/python.exe -B."""
import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
parser = argparse.ArgumentParser(epilog="Alternatively: --batch jobs.json, a list of CLI argument lists, one precision.")
parser.add_argument("--reference", required=True, type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--device", default="cuda")
parser.add_argument("--precision", choices=("fp32","bf16"), default="fp32")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--text", default="こんにちは")
parser.add_argument("--seconds", type=float, default=2)
parser.add_argument("--predict", action="store_true")
parser.add_argument("--steps", type=int, default=40)
parser.add_argument("--ref-wav")
options = parser.add_argument_group("SamplingRequest")
for name in ("original-text", "continuation-wav", "voice-caption", "style-caption"):
    options.add_argument("--" + name)
for name in ("cfg-scale-text", "cfg-scale-speaker", "cfg-scale-voice", "cfg-scale-style",
             "cfg-scale-tag", "cfg-min-t", "cfg-max-t", "cfg-min-t-voice", "cfg-min-t-style",
             "cfg-min-t-tag", "sway-coeff", "truncation-factor", "rescale-k", "rescale-sigma",
             "speaker-kv-scale", "speaker-kv-min-t"):
    options.add_argument("--" + name, type=float)
options.add_argument("--speaker-kv-max-layers", type=int)
options.add_argument("--cfg-guidance-mode", choices=("independent", "alternating"))
options.add_argument("--t-schedule-mode", choices=("linear", "sway"))
group=parser.add_mutually_exclusive_group()
group.add_argument("--no-ref-normalize",dest="ref_normalize_db",action="store_const",const=None,
                   help="Leave input reference loudness unchanged (peak safety still applies)")
group.add_argument("--ref-normalize-db",type=float)
parser.set_defaults(ref_normalize_db=-16.)
parser.add_argument("--noise", type=Path)
parser.add_argument("--trim-tail", action="store_true")
parser.add_argument("--digest-decoder", action="store_true",
                    help="hash but do not store full decoder block tensors for long, windowed comparisons")
parser.add_argument("--no-tf32", action="store_true",help="Disable TF32 in cuBLAS and cuDNN")
if sys.argv[1:2] == ["--batch"] and len(sys.argv) == 3:
    jobs = [parser.parse_args(row) for row in json.loads(Path(sys.argv[2]).read_text("utf8"))]
else:
    jobs = [parser.parse_args()]
if not jobs or len({(a.reference, a.device, a.precision, a.no_tf32) for a in jobs}) != 1:
    parser.error("a batch requires one reference, device, precision and math mode")
for job in jobs:
    if bool(job.continuation_wav) != bool(job.original_text):
        parser.error("--continuation-wav and --original-text must be given together")
    if job.ref_wav and job.voice_caption:
        parser.error("use one speaker source")
args = jobs[0]
sys.path.insert(0, str(args.reference.resolve()))

import numpy as np
import torch
from irodori_tts import generation
from irodori_tts.audio_io import load_audio
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, save_wav

if args.no_tf32:
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
models = args.reference / "models"
rt = InferenceRuntime.from_key(RuntimeKey(
    checkpoint=str(models/"Irodori-TTS-v5-Small/model.safetensors"),
    codec_repo=str(models/"Semantic-DACVAE-Japanese-32dim/weights.pth"),
    model_precision=args.precision, model_device=args.device, codec_device=args.device))

def capture_job(args, stack):
    # Mirror fresh-request behavior without reloading the checkpoint. In
    # particular, re-encode repeated references to collect the encoder layers.
    rt._reference_wavs = type(rt._reference_wavs)()
    rt._encoders_warmed = False
    rt._last_text = rt._last_speaker = None
    overrides = {a.dest: getattr(args, a.dest) for a in options._group_actions
                 if getattr(args, a.dest) is not None}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"args":vars(args), "torch":torch.__version__, "tensors":{},
                "matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32":torch.backends.cudnn.allow_tf32}

    def save(key, x, *, codec=False, row=False):
        if key in manifest["tensors"]:
            return
        if isinstance(x, tuple):
            x = x[0]
        if row:
            x = x[0]
        if codec and x.ndim==3:
            x = x.transpose(1,2)
        arr = x.detach().float().cpu().contiguous().numpy()
        if not np.isfinite(arr).all():
            raise ValueError(f"nonfinite tensor {key}")
        if not (args.digest_decoder and key.startswith("decoder_")):
            arr.tofile(args.out / f"{key}.f32")
        manifest["tensors"][key] = {"shape":list(arr.shape),"dtype":str(x.dtype),
                                    "sha256":hashlib.sha256(arr.tobytes()).hexdigest()}

    def hook(module, name, **kwargs):
        def capture(m, args, output):
            save(name, output, **kwargs)
        stack.callback(module.register_forward_hook(capture).remove)

    def instrument(obj, name, value):
        # Restore the original descriptor lookup when a method came from the class.
        if name in vars(obj):
            stack.callback(setattr, obj, name, vars(obj)[name])
        else:
            stack.callback(delattr, obj, name)
        setattr(obj, name, value)

    m=rt.model
    codec=rt.codec.model
    # The duration pass of a continuation encodes only the new text. The sampler
    # encodes the combined transcript, then the tag-free variant when required.
    encode_tokens = m._encode_tokens
    text_kinds = iter((["new"] if args.predict and args.original_text else []) + ["text", "plain"])
    branch = None
    def capture_tokens(projector, backbone, ids, mask):
        nonlocal branch
        if projector is m.text_encoder:
            branch = next(text_kinds)
        elif projector is m.caption_encoder:
            branch = "voice" if args.voice_caption else None
        elif projector is m.style_encoder:
            branch = "style" if args.style_caption else None
        else:
            raise RuntimeError("unrecognized token projector")
        if branch:
            save("ids" if branch == "text" else branch + "_ids", ids)
        out = encode_tokens(projector, backbone, ids, mask)
        if branch:
            save("projected_" + branch, out)
        return out
    instrument(m, "_encode_tokens", capture_tokens)
    def capture_layer(module, inputs, output, *, name):
        if branch:
            save(branch + "_" + name, output)
    for backbone in (m.pretrained_text_backbone, m.pretrained_caption_backbone):
        for name, layer in backbone.backbone.named_modules():
            if name=="embeddings" or name.startswith("layers.") and (
                  name.count(".")==1 or name.endswith(".attn")):
                stack.callback(layer.register_forward_hook(partial(capture_layer,name=name)).remove)
    def capture_normalized(module, inputs, output):
        if branch in {"new", "plain"}:
            save(branch, output)
    stack.callback(m.text_norm.register_forward_hook(capture_normalized).remove)
    for i, block in enumerate(m.blocks):
        hook(block,f"block_{i}",row=True)
        hook(block.attention,f"attention_{i}",row=True)
    for i,block in enumerate(m.speaker_encoder.blocks):
        hook(block,f"speaker_{i}",row=True)
    for i,block in enumerate(m.prefix_encoder.blocks):
        hook(block,f"prefix_{i}",row=True)
    hook(m.in_proj,"in_proj",row=True)
    hook(m.cond_module,"time",row=True)
    hook(m.duration_predictor,"duration")
    for i, block in enumerate(m.duration_predictor.token_blocks):
        hook(block, f"duration_{i}",row=True)
    for head in ("token_out_proj","unit_out_proj","scope_rate_out_proj"):
        hook(getattr(m.duration_predictor,head),f"duration_{head}")
    for i, layer in enumerate(codec.decoder.model):
        hook(layer,f"decoder_{i}",codec=True)
    hook(codec.quantizer.out_proj,"out_proj",codec=True)
    for i, layer in enumerate(codec.encoder.block):
        hook(layer,f"encoder_{i}",codec=True)

    def capture_ref(module, inputs):
        save("reference",inputs[0])
    stack.callback(codec.encoder.register_forward_pre_hook(capture_ref).remove)
    encode = rt.codec.encode_waveform
    def ref(*a, **kw):
        save("input_audio",a[0] if a else kw["waveform"])
        z = encode(*a,**kw)
        save("reference_latent",z)
        return z
    instrument(rt.codec, "encode_waveform", ref)

    sample=generation.sample_euler_rf_cfg
    velocity=m.velocity
    # A callback marks true Euler boundaries. Alternating CFG can evaluate
    # multiple unpacked velocities for a single step, unlike independent CFG.
    instrument(m, "velocity_graphs", None)
    step=-1
    velocities=[]
    def capture_velocity(x,t,conditions,*a,**kw):
        save(f"step_{step}",x[0])
        save(f"t_{step}",t)
        v=velocity(x,t,conditions,*a,**kw)
        velocities.append(v)
        return v
    instrument(m, "velocity", capture_velocity)

    def sample_with_capture(model,conditions,mask,**kw):
        callback = kw.get("step_callback")
        def tick(index, count):
            nonlocal step
            if index != step + 1:
                raise RuntimeError(f"unexpected step {index} after {step}")
            if step >= 0:
                save(f"velocity_{step}", torch.cat(velocities))
                velocities.clear()
            step = index
            if callback:
                callback(index, count)
        kw["step_callback"] = tick
        for k,v in vars(conditions).items():
            if torch.is_tensor(v):
                save(k,v)
        noise=kw["initial_noise"]
        if args.noise:
            x=torch.from_numpy(np.fromfile(args.noise,dtype="<f4"))
            noise=x.reshape(noise.shape).to(noise)
            kw["initial_noise"]=noise
        save("noise",noise)
        out=sample(model,conditions,mask,**kw)
        save(f"step_{step}",out)
        save("latent",out)
        return out
    instrument(generation, "sample_euler_rf_cfg", sample_with_capture)

    result=rt.synthesize(SamplingRequest(text=args.text, seconds=None if args.predict else args.seconds,
        seed=args.seed,num_steps=args.steps,ref_wav=args.ref_wav,trim_tail=args.trim_tail,
        ref_normalize_db=args.ref_normalize_db, **overrides))
    assert step==args.steps,step
    save("audio",result.audio)
    wav=save_wav(args.out/"audio.wav",result.audio,result.sample_rate)
    # Feed the exact PCM file back through the reference loudness path for
    # the Rust WAV reader + input conditioning regression test.
    pcm,rate=load_audio(wav)
    save("preprocessed",rt.codec._normalize_loudness(pcm,rate,-16.))
    manifest["sample_rate"]=result.sample_rate
    manifest["wav_sha256"]=hashlib.sha256(wav.read_bytes()).hexdigest()
    (args.out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str),"utf8")
    print(f"Wrote {len(manifest['tensors'])} tensors in {args.out}")


for job in jobs:
    with ExitStack() as handles:
        capture_job(job, handles)
