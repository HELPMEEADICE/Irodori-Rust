"""Sweep contiguous BF16 F.linear shapes and parse SM89 cuBLASLt traces.

Run capture and parse in separate processes so cuBLASLt has flushed its log.
Inputs are deterministic synthetic probes, never timing or model accuracy data.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re


# (out_features, in_features, bias); keep reference projections separate
# from packed Rust implementations. The same K,N may occur at several CFG sizes.
TEXT = [(2304, 768, False), (768, 768, False), (6144, 768, False),
        (768, 3072, False), (512, 768, True), (1024, 768, True), (512, 1024, True)]
CONDITIONS = [(1280, 512, False), (1280, 768, False), (1996, 768, False),
              (768, 1996, False), (768, 32, True)]
DIT = [(1280, 1280, False), (3680, 1280, False), (1280, 3680, False),
       (1280, 32, True), (32, 1280, True)]
MODULATION = [(3840, 1280, False), (192, 1280, False), (1280, 192, True)]
FIXTURE_ROWS = {2, 4, 13, 16, 17, 24, 25, 29, 30, 32, 33, 48, 50, 51, 52, 64, 65,
                75, 80, 81, 95, 96, 97, 100, 109, 110, 125, 128, 129, 150, 160, 161,
                177, 192, 193, 200, 224, 225, 240, 247, 248, 250, 256, 257, 288, 289,
                300, 320, 321, 354, 375, 384, 385, 450, 480, 500, 532, 533, 750}


def boundaries(plans):
    """Select both neighbours of every plan change and both sides of gaps."""
    result = {}
    with plans.open("r", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = int(row["n"]), int(row["k"])
            signature = tuple(row[name] for name in (
                "algorithm", "tile", "stages", "splits", "reduction", "swizzle", "custom", "epilogue"))
            result.setdefault(key, {})[int(row["m"])] = signature
    return {key: {m for m, sig in plans.items() if plans.get(m-1) != sig or plans.get(m+1) != sig}
            for key, plans in result.items()}


def capture(out, seed, edges, all_rows):
    selected = boundaries(edges) if edges else None
    out.mkdir(parents=True)
    os.environ.update(CUBLASLT_LOG_LEVEL="2", CUBLASLT_LOG_FILE=str(out / "lt.log"))
    import numpy as np
    import torch

    if torch.cuda.get_device_capability() != (8, 9):
        raise ValueError("SM89 is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.manual_seed(seed)
    metadata = dict(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(), seed=seed, dtype="bf16",
                    allow_bf16_reduced_precision_reduction=True, boundaries=bool(edges), all_rows=all_rows)
    print(metadata, flush=True)
    (out / "device.json").write_text(json.dumps(metadata, indent=2), "utf8")
    with torch.inference_mode(), (out / "fixtures.csv").open("x", newline="", encoding="utf8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["n", "k", "bias", "m"] + (["reference_rows"] if all_rows else []))
        for n, k, bias in TEXT + CONDITIONS + DIT + (MODULATION if all_rows else []):
            rows = list(range(1, 257))
            if (n, k, bias) in DIT:
                rows.extend(range(257, 769))
                rows.extend((1000, 1125, 1500, 1875, 2250, 3000, 3375, 4500))
            elif (n, k, bias) in CONDITIONS:
                rows.extend(range(257, 385))
            elif (n, k, bias) in MODULATION:
                rows = list(range(1, 7))
            fixtures = selected[n, k] if selected else FIXTURE_ROWS.intersection(rows)
            if all_rows:
                fixtures = set(rows)
            name = f"{n}-{k}"
            x = torch.randn((max(rows), k), device="cuda").bfloat16()
            w = (torch.randn((n, k), device="cuda") / k**0.5).bfloat16()
            b = torch.randn(n, device="cuda").bfloat16() if bias else None
            x[:max(fixtures)].float().cpu().numpy().tofile(out / f"{name}-x.f32")
            w.view(torch.uint16).cpu().numpy().tofile(out / f"{name}-w.bf16")
            if b is not None:
                b.float().cpu().numpy().tofile(out / f"{name}-b.f32")
            # Only coalesce fixtures after comparing every output bit. A
            # change of plan may give the same answer, and conversely.
            pending = []
            previous = None

            def flush():
                previous.tofile(out / f"{name}-{len(previous)}.bf16")
                for row in pending:
                    writer.writerow((n, k, int(bias), row, len(previous)))
                pending.clear()

            for m in rows:
                y = torch.nn.functional.linear(x[:m], w, b)
                if all_rows:
                    result = y.view(torch.uint16).cpu().numpy()
                    if previous is not None and not np.array_equal(previous, result[:len(previous)]):
                        flush()
                    previous = result
                    pending.append(m)
                elif m in fixtures:
                    y.view(torch.uint16).cpu().numpy().tofile(out / f"{name}-{m}.bf16")
                    writer.writerow((n, k, int(bias), m))
            if all_rows:
                flush()
            torch.cuda.synchronize()
            print(name, len(rows), flush=True)


def parse(log, output):
    """Keep every observed plan, including alternate algorithms at the same M."""
    counts = Counter()
    with log.open("r", encoding="utf8") as f:
        for line in f:
            if "[Trace][cublasLt" not in line or "Adesc=[type=R_16BF " not in line:
                continue
            layouts = re.findall(r"desc=\[type=R_16BF rows=(\d+) cols=(\d+) ld=(\d+)\]", line)
            if len(layouts) != 4 or "transa=OP_T" not in line:
                raise ValueError(f"unsupported BF16 layout in {line}")
            k, n, _ = layouts[0]
            m = layouts[1][1]
            if layouts != [(k, n, k), (k, m, k), (n, m, n), (n, m, n)]:
                raise ValueError(f"unexpected strides in {line}")
            d = dict(re.findall(r"(\w+)=([A-Za-z0-9_]+)", line))
            plan = (int(d["algoId"]), d.get("tile", "").removeprefix("MATMUL_TILE_"),
                    d.get("stages", "").removeprefix("MATMUL_STAGES_"),
                    int(d.get("numSplitsK", 1)),
                    d.get("reductionScheme", "NONE").removeprefix("REDUCTION_SCHEME_"),
                    int(d.get("ctaSwizzling", 0)), int(d.get("customOption", 0)),
                    int(d["workSpaceSizeInBytes"]), d.get("epilogue", "DEFAULT").removeprefix("EPILOGUE_"))
            counts[int(n), int(k), int(m), *plan] += 1
    if not counts:
        raise ValueError("no BF16 Lt trace entries")
    with output.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("n", "k", "m", "algorithm", "tile", "stages", "splits", "reduction",
                         "swizzle", "custom", "workspace_arg_bytes", "epilogue", "calls"))
        for key in sorted(counts):
            writer.writerow((*key, counts[key]))
    print(f"{sum(counts.values())} calls, {len(counts)} shape/plan pairs. Missing rows are unknown.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", type=Path, help="new fixture directory, requires CUDA")
    mode.add_argument("--log", type=Path, help="existing cuBLASLt trace, CPU only")
    p.add_argument("--csv", type=Path, help="new CSV for --log")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--edges", type=Path, help="use plan boundaries from the first sweep CSV for fixtures")
    subset.add_argument("--all-rows", action="store_true", help="save bitwise fixtures for every shape and modulation")
    p.add_argument("--seed", type=int, default=20261222)
    args = p.parse_args()
    if args.log and (args.edges or args.all_rows):
        p.error("fixture selection requires --capture")
    if bool(args.log) != bool(args.csv):
        p.error("--log and --csv must be provided together")
    if args.log:
        parse(args.log, args.csv)
    else:
        capture(args.capture, args.seed, args.edges, args.all_rows)
