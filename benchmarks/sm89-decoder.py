"""Check and summarize paired stress.ps1 CUDA runs, excluding warmup."""
import csv
import json
import statistics
import sys
from pathlib import Path


def load(root, group, case, config):
    def expected(key):
        mode = config[key]
        return mode[group[0]] if isinstance(mode, dict) else mode

    math, scope = expected("codec_math"), expected("decoder_tf32_scope")
    rows = []
    file = root / f"{case}-{group}" / f"cuda-{case}.jsonl"
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        if "last" not in r:
            continue
        t = r["last"]
        assert (r["backend"], r["dtype"], r["codec"], r["sample_rate"]) == ("cuda", "bf16", "fp32", 48000)
        assert t["steps"] == 40 and t["samples"] == r["seconds"] * 48000
        assert t["reference_schedule"] and not t.get("diagnostic")
        for item in (r, t):
            assert (item["codec_math"], item["decoder_tf32_scope"]) == (math, scope)
        rows.append(r)
    return rows


def summarize(root):
    config = json.loads((root / "config.json").read_text(encoding="utf-8-sig"))
    schedules = {"long": [60], "short": range(1, 6), "standard": [1, 2, 5, 10, 20, 30, 45, 60], "15": [15]}
    assert set(config["cases"]) <= schedules.keys()
    for case, durations in schedules.items():
        if case not in config["cases"]:
            continue
        warmup = config["short_warmup_cycles"] if case == "short" else config["warmup"]
        groups = {g: load(root, g, case, config) for g in ("a1", "b1", "b2", "a2")}
        for sec in durations:
            seeds = None
            for version in ("a", "b"):
                hot = []
                for g in (version + "1", version + "2"):
                    rows = [r for r in groups[g] if r["seconds"] == sec]
                    run = [r for r in rows if not r["warmup"]]
                    assert len(run) == config["runs"] and len(rows) == warmup + len(run)
                    current = [r["last"]["seed"] for r in run]
                    assert seeds is None or seeds == current
                    seeds = current
                    hot.extend(run)
                first = hot[0]
                row = dict(case=case, seconds=sec, version=version, n=len(hot),
                           codec_math=first["codec_math"], decoder_tf32_scope=first["decoder_tf32_scope"])
                for metric in ("sample_ms", "decode_ms", "total_ms"):
                    values = [r["last"][metric] for r in hot]
                    row[metric] = round(statistics.median(values), 3)
                    row["max_" + metric] = round(max(values), 3)
                for key, section, name in (
                    ("app_reserved", "memory", "reserved_peak"), ("app_active", "memory", "peak"),
                    ("cuda_pool", "cuda", "pool_reserved_peak"), ("cuda_used", "cuda", "pool_used_peak"),
                    ("rss", "host", "peak_rss"), ("driver_used", "usage_budget", 0)
                ):
                    row[key + "_peak_bytes"] = max(r[section][name] for r in hot)
                yield row


if __name__ == "__main__":
    results = list(summarize(Path(sys.argv[1])))
    with open(sys.argv[2], "x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
