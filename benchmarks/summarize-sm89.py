"""Reduce the four independent production groups from sm89-r4.ps1."""
import argparse
from collections import defaultdict
import csv
import json
from math import ceil
from pathlib import Path
from statistics import median


def summarize(root):
    data = defaultdict(list)
    series = defaultdict(lambda: defaultdict(list))
    expected = {"standard": [1, 2, 5, 10, 20, 30, 45, 60], "long": [60], "15": [15]}
    for file in sorted(root.glob("*-[ab][12]/cuda-*.jsonl")):
        scenario, group = file.parent.name.split("-")
        if file.name != f"cuda-{scenario}.jsonl":
            raise ValueError(f"unexpected log name {file}")
        first = True
        durations = []
        for line in file.read_text("utf-8-sig").splitlines():
            record = json.loads(line)
            if "last" not in record:
                continue
            last = record["last"]
            if (last.get("diagnostic") or "fp32_sha256" in record or "wav_sha256" in record or
                last["samples"] != record["seconds"] * 48000 or last["frames"] != record["seconds"] * 25 or
                (record["backend"], record["dtype"], record["codec"], record["codec_math"],
                 record["decoder_tf32_scope"], record["sample_rate"], last["steps"],
                 last["reference_schedule"]) != ("cuda", "bf16", "fp32", "tf32", "all", 48000, 40, True)):
                raise ValueError(f"invalid timing record {file}")
            secs = record["seconds"]
            if not durations or secs != durations[-1]:
                durations.append(secs)
            series[scenario, secs][group].append((record["warmup"], last["seed"]))
            if first:
                if not record["warmup"]:
                    raise ValueError("missing warmup")
                data[scenario, int(record["seconds"]), "first", group[0]].append((group, record))
                first = False
            if not record["warmup"]:
                data[scenario, int(record["seconds"]), "hot", group[0]].append((group, record))
        if durations != expected[scenario]:
            raise ValueError(f"incomplete durations in {file}")
    if not data:
        raise ValueError("no data")
    for label, groups in series.items():
        if set(groups) != {"a1", "b1", "b2", "a2"}:
            raise ValueError(f"incomplete groups {label}")
        warmup = [flag for flag, seed in groups["a1"]]
        if (warmup.count(True) < 2 or warmup.count(False) < 5 or warmup != sorted(warmup, reverse=True)
                or any(rows != groups["a1"] for rows in groups.values())):
            raise ValueError(f"warmup or seed mismatch {label}")
    for (scenario, seconds, stage, version), rows in sorted(data.items()):
        count = [sum(group == version + i for group, _ in rows) for i in "12"]
        if count[0] != count[1] or count[0] < (5 if stage == "hot" else 1):
            raise ValueError(f"incomplete {scenario} {version} {stage} {seconds}")
        items = [r for _, r in rows]
        row = dict(scenario=scenario, seconds=seconds, stage=stage, version=version,
                   n=len(rows), setup_ms=round(median(i["setup_ms"] for i in items), 3))
        for name in ("total", "sample", "decode", "prepare"):
            v = sorted(i["last"][name + "_ms"] for i in items)
            for label, value in (("median", median(v)), ("p95", v[ceil(.95 * len(v))-1]), ("max", v[-1])):
                row[f"{name}_{label}_ms"] = round(value, 3)
        for key, section, field in (("app_reserved", "memory", "reserved"),
                                    ("app_reserved_peak", "memory", "reserved_peak"),
                                    ("app_peak", "memory", "peak"),
                                    ("cuda_reserved", "cuda", "pool_reserved"),
                                    ("cuda_peak", "cuda", "pool_reserved_peak"),
                                    ("cuda_used", "cuda", "pool_used"),
                                    ("cuda_used_peak", "cuda", "pool_used_peak"),
                                    ("rss", "host", "rss"), ("peak_rss", "host", "peak_rss"),
                                    ("decode_extra", "last", "decode_extra")):
            row[key + "_max_bytes"] = max(i[section][field] for i in items)
        row["device_used_max_bytes"] = max(i["cuda"]["total"] - i["cuda"]["free"] for i in items)
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = list(summarize(args.input))
    with args.output.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
