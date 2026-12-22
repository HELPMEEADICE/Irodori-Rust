"""Verify matching step-zero RF and text probes against capture_rf.py SHA256."""
import argparse
import csv
import json
from pathlib import Path

from suite import digest


def compare(name, manifest, trace):
    tensors = json.loads(manifest.read_text("utf8"))["tensors"]
    tensors["modulations"] = tensors["modulations_applied"]
    groups = {
        "text": [f"text_{stem}_{i}" for stem in
                 ("attn_norm", "qkv", "q", "k", "v", "y", "mlp_norm", "wi", "geglu", "wo")
                 for i in range(25)],
        "rf": [f"{stem}_{i}" for stem in
               ("attention_in", "attn_q", "attn_k", "attn_v", "attn_y", "block_all")
               for i in range(12)],
        "time_and_output": ["timestep", "time_table", "modulations", "rf_out_norm", "rf_out_proj"],
        "trajectory": ["noise", "latent", *[f"step_{i}" for i in range(41)],
                       *[f"velocity_{i}" for i in range(40)]],
    }
    row = {"case": name}
    failed = []
    for kind, keys in groups.items():
        different = [key for key in keys if digest(trace / f"{key}.f32") != tensors[key]["sha256"]]
        row[kind + "_equal"] = len(keys) - len(different)
        row[kind + "_total"] = len(keys)
        failed.extend(different)
    row["different"] = " ".join(failed)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rf", type=Path, help="directory of capture_rf.py --text-mlp --all-steps --hash-only jobs")
    parser.add_argument("trace", type=Path, help="ada_matrix.py replay without --compact")
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    names = [f"standard{s}" for s in (1, 2, 5, 10, 15, 20, 30, 45, 60)] + ["long", "passage", "seed"]
    rows = [compare(n, args.rf / n / "manifest.json", args.trace / n) for n in names]
    with args.csv.open("x", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    raise SystemExit(int(any(r["different"] for r in rows)))
