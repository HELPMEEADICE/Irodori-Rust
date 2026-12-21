"""Check a same-device Python BF16 long capture against the Rust CUDA trace."""
import argparse
import hashlib
from pathlib import Path

from compare import measure


def check(golden, trace):
    names = ["ids", "noise", "text_embeddings", "projected_text", "text", "time",
             "in_proj", "latent"]
    for i in range(25):
        names.extend((f"text_layers.{i}.attn", f"text_layers.{i}"))
    for i in range(12):
        names.extend((f"attention_{i}", f"block_{i}"))
    names.extend(f"step_{i}" for i in range(41))
    names.extend(f"velocity_{i}" for i in range(40))

    def digest(path):
        with path.open("rb") as f:
            if not path.stat().st_size:
                raise ValueError(f"empty capture {path}")
            return hashlib.file_digest(f, "sha256").digest()

    different = []
    for name in names:
        file = name + ".f32"
        if digest(golden / file) != digest(trace / file):
            different.append(name)
    print(f"{len(names) - len(different)}/{len(names)} identical tensors")
    if different:
        print("Different tensors:", *different)
    passed = not different
    for name in ("audio.f32", "audio.wav"):
        r = measure(golden / name, trace / name)
        if "error" in r or r["reference"]["length"] != 60 * 48000:
            raise ValueError(f"invalid long audio {name}: {r}")
        print(name, "cosine", r["cosine"], "max_abs", r["max_abs"])
        passed &= r["cosine"] >= 0.995 and r["max_abs"] <= 0.20
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if check(args.golden, args.trace) else 1)
