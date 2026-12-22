"""Same-device SM89 validation. Run capture and replay separately, never as timing."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from suite import CASES, LIMITS, codec_math, digest, required
from compare import measure

ROOT = Path(__file__).resolve().parents[2]
STANDARD = "こんにちは。今日はいい天気ですね。"
PASSAGE = STANDARD + "午後は一緒に公園を散歩しませんか？"


def cases(voice):
    for s in (1, 2, 5, 10, 15, 20, 30, 45, 60):
        yield f"standard{s}", STANDARD, s, 42, {}
    yield "long", (ROOT / "benchmarks/long.txt").read_text("utf8").strip(), 60, 42, {}
    yield "passage", PASSAGE, None, 42, {}
    yield "aligned", PASSAGE, 7.08, 42, {}
    yield "seed", STANDARD, 5, 2026, {}
    yield "cfg1", STANDARD, 2, 101, {"cfg_scale_text": 1.0}
    for name in ("bf16", "tag", "caption", "alternating", "ref", "continuation", "kv", "sway", "rescale"):
        spec = CASES[name].copy()
        for key in ("ref_wav", "continuation_wav"):
            if key in spec:
                spec[key] = str(voice.resolve())
        yield name, spec.pop("text", "こんにちは"), None if spec.pop("predict", False) else 2, 42, spec


def boundary_cases():
    # Separate numerical fixtures. The official 110-token long prompt stays intact.
    source = (ROOT / "benchmarks/long.txt").read_text("utf8").strip()
    for tokens, chars in ((96, 236), (97, 241), (109, 277), (128, 322), (129, 326)):
        yield f"tokens{tokens}", (source * 2)[:chars], 60, 42, {}
    yield "cfg0", STANDARD, 2, 101, {"cfg_scale_text": 0.0}


def jobs(args):
    selected = list(boundary_cases() if args.boundaries else cases(args.voice))
    if args.clone_long:
        text = (ROOT / "benchmarks/long.txt").read_text("utf8").strip()
        selected = [("clone60", text, 60, 42, {"ref_wav": str(args.voice.resolve())})]
    if args.cases and set(args.cases).difference(item[0] for item in selected):
        raise ValueError("unknown case in the selected suite")
    for name, text, seconds, seed, spec in selected:
        if args.cases and name not in args.cases:
            continue
        common = ["--text", text, "--steps", "40", "--seed", str(seed)]
        if seconds:
            common += ["--seconds", str(seconds)]
        yield name, common, seed, seconds, spec


def capture(args):
    args.golden.mkdir(parents=True)
    tasks = []
    for name, common, _, seconds, spec in jobs(args):
        cmd = ["--reference", str(args.reference.resolve()), "--precision", "bf16",
               "--no-tf32", "--out", str(args.golden / name), *common]
        if not seconds:
            cmd.append("--predict")
        if args.noise:
            cmd.extend(["--noise", str(args.noise.resolve(strict=True))])
        if (args.boundaries or args.clone_long or args.noise) and seconds == 60:
            cmd.append("--digest-decoder")
        for key, value in spec.items():
            cmd.extend(["--" + key.replace("_", "-"), str(value)])
        tasks.append(cmd)
    path = args.golden / "jobs.json"
    path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), "utf8")
    # torchaudio 2.10 raises ImportError on hosts without TorchCodec. Route only
    # that missing dependency through the reference project's soundfile fallback.
    import runpy
    import torchaudio
    def fallback(fn):
        def wrapped(*a, **kw):
            try:
                return fn(*a, **kw)
            except ImportError as exc:
                if "torchcodec" not in str(exc).lower():
                    raise
                raise RuntimeError("TorchCodec unavailable") from exc
        return wrapped
    torchaudio.load = fallback(torchaudio.load)
    torchaudio.save = fallback(torchaudio.save)
    sys.argv = ["capture.py", "--batch", str(path)]
    runpy.run_path(str(Path(__file__).with_name("capture.py")), run_name="__main__")


def replay(args):
    args.out.mkdir(parents=True)
    binary = digest(args.exe)
    (args.out / "binary.sha256").write_text(binary + "\n", "utf8")
    limits = LIMITS["bf16"]
    summary = []
    for name, common, seed, seconds, spec in jobs(args):
        ref = args.golden / name
        dst = (args.review or args.out) / name
        report = args.out / name
        report.mkdir()
        meta = json.loads((ref / "manifest.json").read_text("utf8"))
        cfg = meta["args"]
        if (cfg["text"], cfg["steps"], cfg["seed"], cfg["precision"], cfg["predict"],
            cfg["seconds"] if not cfg["predict"] else None, cfg["no_tf32"]) != (
                common[1], 40, seed, "bf16", not seconds, seconds, True):
            raise ValueError(f"stale reference {name}")
        if any(cfg[k] != v for k, v in spec.items()):
            raise ValueError(f"wrong conditions {name}")
        if digest(ref / "noise.f32") != meta["tensors"]["noise"]["sha256"]:
            raise ValueError("wrong noise")
        if args.noise and digest(args.noise) != digest(ref / "noise.f32"):
            raise ValueError("external noise differs from the stored BF16 initial state")
        if name.startswith("tokens") and (ref / "ids.f32").stat().st_size // 4 != int(name[6:]):
            raise ValueError("unexpected token count")
        cmd = [args.exe, "synthesize", "--models", args.reference / "models",
               "--backend", "cuda", "--dtype", "bf16", "--decoder-math", args.decoder_math,
               "--no-trim", "--noise", ref / "noise.f32", *common,
               "--params", json.dumps(spec, ensure_ascii=False, separators=(",", ":"))]
        keys = required(name if name in CASES else "bf16")
        if name == "clone60":
            keys = {k for k in required("ref") if not k.startswith("duration")}
        if name == "passage":
            keys.update(("duration", "duration_token_out_proj", "duration_0", "duration_1", "duration_2"))
        # Long decoder tiles overwrite each other. Compare those separately by
        # ordered hashes between builds instead of comparing a tile to full PCM.
        tiled = (ref / "noise.f32").stat().st_size > 120 * 32 * 4
        if tiled:
            keys = {k for k in keys if not k.startswith("decoder_") and k != "out_proj"}
        # Upstream DACVAE uses four DecoderBlocks. Rust exposes six
        # checkpoints per block, including its output at indices 6,12,18,24.
        blocks = {f"decoder_{6*i}": f"decoder_{i}" for i in range(1, 5)}
        if not tiled and "decoder_24" not in meta["tensors"]:
            keys = {k for k in keys if not k.startswith("decoder_") or k == "decoder_0" or k in blocks}
        else:
            blocks = {}
        trace = keys | {"modulations", "time_table", "rf_out_norm", "rf_out_proj", "timestep"} | {
            f"{k}_{i}" for i in range(12) for k in ("attn_q", "attn_k", "attn_v", "attn_y", "attention_in", "block_all")}
        trace.update(f"text_{k}_{i}" for i in range(25)
                     for k in ("qkv", "q", "k", "v", "y", "wi", "geglu", "wo", "attn_norm", "mlp_norm"))
        if args.compact:
            trace = keys
        errors = []
        for mode in ("production", "trace"):
            env = dict(os.environ)
            extra = []
            if mode == "trace":
                env.update(IRO_TRACE_FILTER=",".join(sorted(trace)), IRO_TRACE_HASHES="1")
                extra = ["--trace", dst]
                if not tiled:
                    extra.extend(["--tile", "0"])
            if digest(args.exe) != binary:
                raise RuntimeError("executable changed")
            if not args.review:
                with (dst / f"{mode}.log").open("xb") as log, (dst / f"{mode}.json").open("xb") as stats:
                    rc = subprocess.call([*cmd, *extra, "--output", dst / f"{mode}.wav"],
                                         stdout=stats, stderr=log, env=env)
            if (not args.review and rc) or not (dst / f"{mode}.json").stat().st_size:
                errors.append(mode)
                break
            info = json.loads((dst / f"{mode}.json").read_text("utf8"))
            actual = codec_math(info, args.decoder_math)
            scope = "all" if actual == "tf32" else "off"
            last = info["last"]
            if not last.get("reference_schedule") or info["codec"] != "fp32" or info["backend"] != "cuda":
                errors.append(mode + "_schedule")
            if (info["sample_rate"], info["dtype"], info["decoder_tf32_scope"], last["steps"],
                    last["seed"], last["samples"]) != (48000, "bf16", scope, 40, seed,
                                                        (ref / "audio.f32").stat().st_size // 4):
                errors.append(mode + "_metadata")
        row = dict(case=name, seed=seed, codec_math=args.decoder_math,
                   decoder_tf32_scope="all" if args.decoder_math == "tf32" else "off",
                   frames=(ref / "noise.f32").stat().st_size // 128,
                   tokens=(ref / "ids.f32").stat().st_size // 4, exact=0, checked=0,
                   first="", latent_l2="", wav_cos="", wav_max="", production_cos="", same_wav=False, errors="", audio_cos="", audio_max="", latent_max="")
        if not errors:
            pairs = {}
            order = [line.split()[1] for line in (dst / "trace.log").read_text("utf8").splitlines()
                     if line.startswith("trace_sha256 ")]
            for key in dict.fromkeys([*(n for n in order if n in keys), *sorted(keys), "audio.wav", "production.wav"]):
                filename = key if key.endswith(".wav") else key + ".f32"
                source = ref / ("audio.wav" if filename.endswith(".wav") else blocks.get(key, key) + ".f32")
                target = dst / filename
                if not source.exists() or not target.exists():
                    errors.append(filename + "_missing")
                    continue
                if not source.stat().st_size or not target.stat().st_size:
                    errors.append(filename + "_empty")
                    continue
                if not filename.endswith(".wav") and digest(source) != meta["tensors"][source.stem]["sha256"]:
                    raise ValueError(f"stale reference tensor: {source.name}")
                if filename.endswith(".wav") and digest(source) != meta["wav_sha256"]:
                    raise ValueError("wrong reference WAV")
                if digest(source) == digest(target):
                    metric = dict(bitwise_file=True, max_abs=0, relative_l2=0, cosine=1)
                else:
                    metric = measure(source, target)
                pairs[key] = metric
                if "error" in metric or "empty" in metric:
                    errors.append(key)
                    continue
                if key not in ("audio", "audio.wav", "production.wav") and not key.startswith("decoder_") and key != "out_proj":
                    row["checked"] += 1
                    if metric["bitwise_file"]:
                        row["exact"] += 1
                    elif not row["first"]:
                        row["first"] = key
                if (float(metric["relative_l2"]) > limits["relative_l2"] or
                    key == "latent" and metric["max_abs"] > limits["latent_abs"] or
                    (key == "noise" or key == "ids" or key.endswith("_ids")) and not metric["bitwise_file"] or
                    key in ("audio", "audio.wav", "production.wav") and (
                        metric["max_abs"] > limits["audio_abs"] or metric["cosine"] < limits["audio_cosine"])):
                    errors.append(key)
            (report / "metrics.json").write_text(json.dumps(pairs, indent=2), "utf8")
            row.update(audio_cos=pairs.get("audio", {}).get("cosine"),
                       audio_max=pairs.get("audio", {}).get("max_abs"),
                       latent_max=pairs.get("latent", {}).get("max_abs"),
                       latent_l2=pairs.get("latent", {}).get("relative_l2"),
                       wav_cos=pairs.get("audio.wav", {}).get("cosine"),
                       wav_max=pairs.get("audio.wav", {}).get("max_abs"),
                       production_cos=pairs.get("production.wav", {}).get("cosine"),
                       same_wav=digest(dst / "production.wav") == digest(dst / "audio.wav"))
            if not row["same_wav"]:
                errors.append("production_trace_mismatch")
        row["errors"] = " ".join(errors)
        summary.append(row)
        print(name, row["exact"], row["checked"], row["first"], row["wav_cos"], len(errors), flush=True)
        with (args.out / "matrix.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
            w.writeheader()
            w.writerows(summary)
    return any(row["errors"] for row in summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--golden", type=Path, required=True)
    p.add_argument("--voice", type=Path, required=True)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--noise", type=Path, help="one explicit case, BF16-representable values stored as little-endian f32")
    suite = p.add_mutually_exclusive_group()
    suite.add_argument("--clone-long", action="store_true", help="official 60 s text plus reference voice")
    suite.add_argument("--boundaries", action="store_true", help="separate token boundaries and zero guidance")
    p.add_argument("--compact", action="store_true", help="omit optional Rust-only probes, compare every required key")
    p.add_argument("--exe", type=Path)
    p.add_argument("--decoder-math", choices=("tf32", "fp32", "fp16_acc32"), default="tf32",
                   help="Rust replay only. Python Golden always uses strict FP32 decoding.")
    p.add_argument("--out", type=Path)
    p.add_argument("--review", type=Path, help="offline, reuse an existing replay directory")
    args = p.parse_args()
    if args.noise and len(args.cases or []) != 1:
        p.error("--noise requires exactly one named case via --cases")
    if bool(args.exe) != bool(args.out):
        p.error("supply both --exe and --out for replay")
    if args.review and not args.exe:
        p.error("--review requires the original --exe and a fresh --out")
    if args.review:
        if (args.review / "binary.sha256").read_text("utf8").strip() != digest(args.exe):
            p.error("replay binary changed")
    sys.exit(replay(args) if args.exe else capture(args))
