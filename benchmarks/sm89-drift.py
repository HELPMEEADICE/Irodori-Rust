"""Compare long hot requests with device-wide nvidia-smi observations.

Pass stress.ps1 output directories or sm89-r4.ps1 roots. Sensor samples
include setup and warmup. They do not have per-request timestamps.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def summarize(folder):
    path = folder / "cuda-long.jsonl"
    hot = []
    for line in path.read_text("utf-8-sig").splitlines():
        row = json.loads(line)
        if "last" not in row:
            continue
        last = row["last"]
        if (last.get("diagnostic") or "fp32_sha256" in row or "wav_sha256" in row or
                (row["backend"], row["dtype"], row["codec"], row["codec_math"],
                 row["decoder_tf32_scope"], row["sample_rate"], last["steps"],
                 last["samples"], last["frames"], last["reference_schedule"]) !=
                ("cuda", "bf16", "fp32", "fp16_acc32", "off", 48000, 40, 2880000, 1500, True)):
            raise ValueError(f"unexpected long configuration in {path}")
        if not row["warmup"]:
            hot.append(last)
    if len(hot) < 2:
        raise ValueError(f"need at least two hot requests in {path}")

    with Path(str(path) + ".gpu.csv").open(encoding="utf-8-sig") as f:
        reader = csv.reader(f, skipinitialspace=True)
        fields = next(reader)
        sensors = [dict(zip(fields, r)) for r in reader if len(r) == len(fields)]
    if len({r.get("index", r["name"]) for r in sensors}) != 1:
        raise ValueError(f"need one GPU for {path}")

    def number(r, key):
        return float(r[key].split()[0])

    busy = [r for r in sensors if number(r, "utilization.gpu [%]") >= 95]
    if not busy:
        raise ValueError(f"no high utilization samples for {path}")
    n = min(10, len(hot) // 2)

    def ms(rows, key="total_ms"):
        return round(median(r[key] for r in rows), 3)

    result = dict(hot=len(hot), sample_ms=ms(hot, "sample_ms"), decode_ms=ms(hot, "decode_ms"),
                  total_ms=ms(hot), window=n, first_ms=ms(hot[:n]), last_ms=ms(hot[-n:]),
                  busy_samples=len(busy), device_peak_mib=int(max(number(r, "memory.used [MiB]") for r in sensors)))
    for col, key in [("sm_mhz", "clocks.current.sm [MHz]"), ("watts", "power.draw [W]"),
                     ("temp_c", "temperature.gpu")]:
        result[col] = round(median(number(r, key) for r in busy), 2)
    for event in ["sw_power_cap", "sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown"]:
        key = "clocks_event_reasons." + event
        values = [r.get(key) for r in busy]
        result[event] = sum(v == "Active" for v in values) if set(values) <= {"Active", "Not Active"} else ""
    return result


def groups(root):
    if (root / "cuda-long.jsonl").exists():
        yield dict(run=root.name, group="", **summarize(root))
    else:
        cfg = json.loads((root / "config.json").read_text("utf-8-sig"))
        for name in cfg["order"]:
            data = summarize(root / ("long-" + name))
            if data["hot"] != cfg["runs"]:
                raise ValueError(f"incomplete group {name}")
            yield dict(run=root.name, group=name, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    records = [record for root in args.roots for record in groups(root)]
    with args.out.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
