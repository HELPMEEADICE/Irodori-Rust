"""Supplement a default-guidance text or continuation capture with RF inputs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path, help="existing capture.py output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hash-only", action="store_true", help="keep tensor shapes and SHA256 only")
    parser.add_argument("--text-mlp", action="store_true", help="also record each ModernBERT MLP")
    parser.add_argument("--step", type=int, default=0, help="zero-based RF step for block and SDPA traces")
    parser.add_argument("--all-steps", action="store_true", help="also save every RF input, velocity and CFG batch")
    parser.add_argument("--rf-mlp", type=int, help="export QKV projections and MLP fixtures for one RF block")
    parser.add_argument("--blocks", type=int, choices=range(1, 13), default=12,
                        help="store only the first N RF blocks while evaluating all 12")
    parser.add_argument("--also", nargs=3, metavar=("BASE", "OUT", "STEP"), action="append",
                        help="trace another case with the same runtime, flags and precision")
    args = parser.parse_args()
    if args.rf_mlp is not None and not 0 <= args.rf_mlp < 12:
        parser.error("--rf-mlp must be between 0 and 11")
    root = args.reference.resolve()
    jobs = []
    destinations = set()
    for src, dest, step in [(args.base, args.out, args.step), *(args.also or [])]:
        dest = Path(dest).resolve()
        if dest.is_relative_to(root) or dest.exists() or dest in destinations:
            parser.error("choose distinct new output directories outside the reference tree")
        destinations.add(dest)
        if not str(step).isdigit() or not 0 <= int(step) < 40:
            parser.error("step must be between 0 and 39")
        base = json.loads((Path(src) / "manifest.json").read_text("utf8"))
        opts = base["args"]
        if (base["matmul_tf32"] or base["cudnn_tf32"] or opts["trim_tail"]
                or opts.get("cfg_guidance_mode") not in (None, "independent")
                or opts["steps"] != 40 or any(opts.get(k) for k in ("ref_wav", "voice_caption", "style_caption"))):
            parser.error("expected default text or continuation guidance, 40 steps, no trim, no TF32")
        if opts.get("continuation_wav"):
            if not opts.get("original_text") or args.text_mlp:
                parser.error("continuation requires original text and does not support --text-mlp")
            if "input_sha256" in base and hashlib.sha256(Path(opts["continuation_wav"]).read_bytes()).hexdigest() != base["input_sha256"]:
                parser.error("changed continuation audio")
        jobs.append((base, argparse.Namespace(out=dest, step=int(step), rf_mlp=args.rf_mlp,
                                               hash_only=args.hash_only, text_mlp=args.text_mlp, blocks=args.blocks, all_steps=args.all_steps)))
    if len({base["args"]["precision"] for base, _ in jobs}) != 1:
        parser.error("all captures must use the same precision")
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(root))
    import torch
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    rt = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=str(root / "models/Irodori-TTS-v5-Small/model.safetensors"),
        codec_repo=str(root / "models/Semantic-DACVAE-Japanese-32dim/weights.pth"),
        model_precision=opts["precision"], model_device="cuda", codec_device="cuda"))
    rt.model.velocity_graphs = None
    for base, args in jobs:
        with ExitStack() as stack:
            rt._last_text = rt._last_speaker = None
            capture(rt, base, args, stack)


def capture(rt, base, args, stack):
    import torch
    from irodori_tts.inference_runtime import SamplingRequest
    from irodori_tts import generation

    args.out.mkdir(parents=True)
    model = rt.model
    opts = base["args"]
    tensors = {}

    def hook(module, fn, *, before=False):
        register = module.register_forward_pre_hook if before else module.register_forward_hook
        stack.callback(register(fn).remove)

    def save(name, tensor, *, selected_step=False):
        array = tensor.detach().float().cpu().contiguous().numpy()
        digest = hashlib.sha256(array).hexdigest()
        if name in base["tensors"] and not selected_step:
            if digest != base["tensors"][name]["sha256"]:
                raise ValueError(f"different {name} from base, cannot combine captures")
        else:
            if not torch.isfinite(torch.from_numpy(array)).all():
                raise ValueError(f"nonfinite tensor {name}")
            if not args.hash_only:
                array.tofile(args.out / (name + ".f32"))
        tensors[name] = dict(sha256=digest, shape=list(array.shape), dtype=str(tensor.dtype))

    timesteps, times, mods = [], [], []
    cfg_rows = []
    text_layers = 0
    rf_layers = 0
    continuation = bool(opts.get("continuation_wav"))
    skip_text = 25 if continuation and opts.get("predict") else 0
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def trace_sdpa(query, key, value, attn_mask=None, *a, **kw):
        nonlocal text_layers, rf_layers, skip_text
        y = sdpa(query, key, value, attn_mask, *a, **kw)
        if query.shape[1] == 20 and len(times) == args.step + 1 and rf_layers < args.blocks:
            # PyTorch SDPA accepts both boolean keep masks and additive
            # masks with zero for valid keys. Compact in the original order.
            mask = attn_mask[0, 0, 0]
            valid = mask if mask.dtype == torch.bool else mask == 0
            prefix, i = "attn", rf_layers
            if continuation:
                # The real masked call has a hole before the prefix. Re-evaluate
                # one branch with its original mask, then compact K/V and keep
                # the bias stride aligned. Neither probe affects model output.
                dense = sdpa(query[:1], key[:1], value[:1], attn_mask[:1], *a, **kw)
                k, v = (t[:1].transpose(1, 2)[:, valid].transpose(1, 2) for t in (key, value))
                size = k.shape[2]
                bias = attn_mask.new_full((1, 1, 1, (size + 7) // 8 * 8), mask.dtype == torch.bool)[..., :size]
                compact = sdpa(query[:1], k, v, bias, *a, **kw)
                save(f"attn_valid_{i}", valid)
                save(f"attn_dense_y_{i}", dense[0].transpose(0, 1))
                save(f"attn_compact_y_{i}", compact[0].transpose(0, 1))
            rf_layers += 1
        elif query.shape[1] == 12 and text_layers < 25:
            if skip_text:
                skip_text -= 1
                return y
            valid = slice(None)
            prefix, i = "text", text_layers
            text_layers += 1
        else:
            return y
        for name, t in zip("qkvy", (query, key, value, y), strict=True):
            arr = t[0].transpose(0, 1)
            save(f"{prefix}_{name}_{i}", arr[valid] if name in "kv" else arr)
        return y

    def trace_block(i):
        def before(_, inputs):
            if len(times) == args.step + 1:
                save(f"attention_in_{i}", inputs[0])
                for name, t in zip("kv", inputs[3][:2], strict=True):
                    mask = inputs[1].text_mask
                    save(f"kv_{i}_text_{name}", t[0, mask[0]])
                    if "plain_ids" in base["tensors"] and t.shape[0] == 3:
                        save(f"kv_{i}_plain_{name}", t[2, mask[2]])
                if continuation:
                    for name, t in zip("kv", inputs[3][-2:], strict=True):
                        save(f"kv_{i}_latent_{name}", t[0, inputs[1].prefix_mask[0]])
        def after(_, inputs, output):
            if len(times) == args.step + 1:
                save(f"block_all_{i}", output)
                if args.step or f"block_{i}" not in base["tensors"]:
                    save(f"block_{i}", output[0], selected_step=True)
        return before, after

    def trace_selected(key):
        def hook(module, inputs, output):
            if len(times) == args.step + 1:
                save(key, output[0], selected_step=True)
        return hook

    def trace_modulation(layer):
        fn = layer.modulation
        def modulation(embedding):
            triple = fn(embedding)
            mods.extend(t[0, 0] for t in triple)
            return triple
        return modulation

    if args.text_mlp:
        def save_output(key):
            def hook(module, inputs, output):
                save(key, output[0])
            return hook

        def save_input(key):
            def hook(module, inputs):
                save(key, inputs[0][0])
            return hook

        for i, layer in enumerate(model.pretrained_text_backbone.backbone.layers):
            hook(layer.attn_norm, save_output(f"text_attn_norm_{i}"))
            hook(layer.attn.Wqkv, save_output(f"text_qkv_{i}"))
            hook(layer.mlp_norm, save_output(f"text_mlp_norm_{i}"))
            hook(layer.mlp.Wi, save_output(f"text_wi_{i}"))
            hook(layer.mlp.Wo, save_input(f"text_geglu_{i}"), before=True)
            hook(layer.mlp.Wo, save_output(f"text_wo_{i}"))

    if continuation:
        def trace_prefix(name):
            def record(module, inputs, output):
                save(name, output[0])
            return record
        hook(model.prefix_encoder.in_proj, trace_prefix("prefix_in_proj"))
        for i, block in enumerate(model.prefix_encoder.blocks):
            hook(block, trace_prefix(f"prefix_{i}"))
        first = model.prefix_encoder.blocks[0]
        hook(first.attention, trace_prefix("prefix_attention_0"))
        hook(first.mlp_norm, trace_prefix("prefix_mlp_norm_0"))
        for name in ("w1", "w2", "w3"):
            hook(getattr(first.mlp, name), trace_prefix(f"prefix_{name}_0"))
        def save_swiglu(module, inputs):
            save("prefix_swiglu_0", inputs[0][0])
        hook(first.mlp.w2, save_swiglu, before=True)
        hook(model.prefix_norm, trace_prefix("prefix"))
    for i, block in enumerate(model.blocks):
        if i < args.blocks:
            before, after = trace_block(i)
            hook(block.attention, before, before=True)
            if args.step or f"attention_{i}" not in base["tensors"]:
                hook(block.attention, trace_selected(f"attention_{i}"))
            hook(block, after)
        for sub in (block.attention_adaln, block.mlp_adaln):
            stack.enter_context(patch.object(sub, "modulation", trace_modulation(sub)))
    def trace_time(module, inputs, output):
        cfg_rows.append(inputs[0].shape[0])
        timesteps.append(inputs[0][0])
        times.append(output[0])

    def trace_output(module, inputs, output):
        if len(times) == args.step + 1:
            save("rf_out_norm" if module is model.out_norm else "rf_out_proj", output)

    hook(model.out_norm, trace_output)
    hook(model.out_proj, trace_output)
    if args.step or "in_proj" not in base["tensors"]:
        hook(model.in_proj, trace_selected("in_proj"))
    if args.rf_mlp is not None:
        attention = model.blocks[args.rf_mlp].attention
        for name in ("wq", "wk", "wv", "gate", "wo"):
            def raw_projection(module, inputs, output, name=name):
                if len(times) == args.step + 1:
                    save("rf_" + name, output)
            hook(getattr(attention, name), raw_projection)
        mlp = model.blocks[args.rf_mlp].mlp

        def trace_mlp(module, inputs, output):
            if len(times) != args.step + 1:
                return
            if module is mlp.w1:
                save("mlp_input", inputs[0])
            if module is mlp.w2:
                save("mlp_swiglu", inputs[0])
            name = "w1" if module is mlp.w1 else "w2" if module is mlp.w2 else "w3"
            save("mlp_" + name + "_weight", module.weight)
            save("mlp_" + name, output)

        for layer in (mlp.w1, mlp.w2, mlp.w3):
            hook(layer, trace_mlp)
    hook(model.cond_module, trace_time)
    if args.all_steps:
        velocity = model.velocity

        def trace_velocity(x, t, *a, **kw):
            step = len(times)
            save(f"step_{step}", x[0])
            save(f"t_{step}", t)
            result = velocity(x, t, *a, **kw)
            save(f"velocity_{step}", result)
            return result

        stack.enter_context(patch.object(model, "velocity", trace_velocity))
    sample = generation.sample_euler_rf_cfg

    def trace_sample(*a, **kw):
        save("noise", kw["initial_noise"])
        out = sample(*a, **kw)
        if args.all_steps:
            save("step_40", out)
        save("latent", out)
        return out

    with patch.object(torch.nn.functional, "scaled_dot_product_attention", trace_sdpa), \
            patch.object(generation, "sample_euler_rf_cfg", trace_sample):
        result = rt.synthesize(SamplingRequest(text=opts["text"], seconds=None if opts.get("predict") else opts["seconds"],
            seed=opts["seed"], num_steps=opts["steps"], trim_tail=False,
            original_text=opts.get("original_text"), continuation_wav=opts.get("continuation_wav")))
    save("audio", result.audio)
    if (len(times), len(mods), text_layers, rf_layers) != (40, 40 * 72, 25, args.blocks):
        raise RuntimeError(f"unexpected model trace: {len(times)}, {len(mods)}, {text_layers}, {rf_layers}")
    save("timestep", torch.stack(timesteps))
    if args.step or "time" not in base["tensors"]:
        save("time", times[args.step], selected_step=True)
    save("time_table", torch.stack(times))
    table = torch.stack(mods).view(40, 72, 1280).transpose(0, 1)
    save("modulations", table)
    if args.hash_only:
        # Rust stores the effective scale used in the forward method.
        applied = table.clone()
        applied[1::3] = 1.0 + applied[1::3]
        save("modulations_applied", applied)
    (args.out / "manifest.json").write_text(json.dumps(dict(tensors=tensors,
        cfg_rows=cfg_rows, blocks=args.blocks,
        step=args.step, rf_mlp=args.rf_mlp, torch=torch.__version__, precision=opts["precision"]), indent=2), "utf8")
    print(f"Verified base noise, latent, audio. Wrote {len(tensors)-3} additional tensors to {args.out}")


if __name__ == "__main__":
    main()
