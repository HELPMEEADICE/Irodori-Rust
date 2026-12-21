"""CPU-only BF16 comparison of two 40-step Rust traces (IRO_TRACE_HASHES=1).

Pass the directories containing noise.f32. Each sibling trace.log must contain
stderr from the same synthesis. Repeated writes have ordered hash/shape checks;
numeric metrics cover only the final value retained in each file.
"""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite import LIMITS, STEPS, group, measure, required


def sampling_keys():
    keys = {"audio", "ids", "in_proj", "latent", "modulations", "noise", "projected_text", "text", "time"}
    for name in ("attention", "attention_in", "attn_k", "attn_q", "attn_v", "attn_y", "block", "block_all"):
        keys |= group(name, 12)
    return keys | group("step", STEPS + 1) | group("velocity", STEPS)


def inspect(folder, sampling_only=False):
    records = []
    latest = {}
    for line in (folder.parent / "trace.log").read_text("utf-8-sig").splitlines():
        if line.startswith("trace_sha256 "):
            _, name, rows, width, digest = line.split()
            shape = int(rows), int(width)
            records.append((name, shape, digest))
            latest[name] = shape, digest
    names = {p.stem for p in folder.glob("*.f32")}
    missing = (sampling_keys() if sampling_only else required("bf16")) - names
    if missing or names != set(latest) | {"audio"}:
        raise ValueError(f"{folder}: incomplete trace or log, missing={sorted(missing)}")
    for name, ((rows, width), _) in latest.items():
        if min(rows, width) <= 0 or (folder / (name + ".f32")).stat().st_size != 4 * rows * width:
            raise ValueError(f"{folder}: invalid shape for {name}")
    return records, latest


def compare(base, candidate, out, sampling_only=False):
    a, left = inspect(base, sampling_only)
    b, right = inspect(candidate, sampling_only)
    changed = {}
    for (name, shape, x), (other, dims, y) in zip(a, b, strict=True):
        if (name, shape) != (other, dims):
            raise ValueError(f"ordered shape mismatch: {name}{shape} vs {other}{dims}")
        if x != y and (name in {"noise", "ids", "reference"} or name.endswith("_ids")):
            raise ValueError(f"different input: {name}")
        changed[name] = changed.get(name, 0) + int(x != y)
    limits = LIMITS["bf16"]
    failures = 0
    rows = []
    samples = None
    for name in [*(k + ".f32" for k in left), "audio.f32", "audio.wav"]:
        metrics = measure(base / name, candidate / name)
        if "error" in metrics or metrics.get("empty"):
            raise ValueError(f"{name}: {metrics.get('error', 'empty')}")
        key = Path(name).stem
        length = metrics["reference"]["length"]
        if key in left:
            for side, log in (("reference", left), ("actual", right)):
                if metrics[side]["sha256"] != log[key][1]:
                    raise ValueError(f"{name}: stale file or log ({side})")
        elif name == "audio.f32":
            samples = length
        elif length != samples:
            raise ValueError("WAV and audio.f32 lengths differ")
        ok = float(metrics["relative_l2"]) <= limits["relative_l2"]
        if name == "latent.f32":
            ok &= metrics["max_abs"] <= limits["latent_abs"]
        if key == "audio":
            ok &= metrics["max_abs"] <= limits["audio_abs"] and metrics["cosine"] >= limits["audio_cosine"]
        failures += int(not ok)
        rows.append((name, length, changed.get(key), metrics["bitwise_file"],
                     metrics["relative_l2"], metrics["cosine"], metrics["snr_db"], metrics["max_abs"], ok))
    with out.open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("name", "length", "changed_writes", "bitwise_file", "relative_l2",
                         "cosine", "snr_db", "max_abs", "within_bf16_limits"))
        writer.writerows(rows)
    print(f"{sum(changed.values())}/{len(a)} writes changed; {failures}/{len(rows)} files over BF16 limits")
    return int(failures != 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sampling-only", action="store_true",
                        help="require DiT internals, all Euler steps and audio, omit decoder and text layers")
    args = parser.parse_args()
    sys.exit(compare(args.base, args.candidate, args.out, args.sampling_only))
