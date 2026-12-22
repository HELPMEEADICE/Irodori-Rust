"""Check a same-device Python BF16 capture against a Rust Vulkan or CUDA trace."""
import argparse
import hashlib
from pathlib import Path

from compare import measure


def check(golden, trace, seconds=60):
    if seconds <= 0:
        raise ValueError("expected a positive duration")
    # Follow execution order so the first mismatch identifies the earliest
    # divergent checkpoint, even when the final latent also differs.
    names = ["ids", "text_embeddings"]
    for i in range(25):
        names.extend((f"text_layers.{i}.attn", f"text_layers.{i}"))
    names.extend(("projected_text", "text", "noise", "step_0", "time", "in_proj"))
    for i in range(12):
        names.extend((f"attention_{i}", f"block_{i}"))
    for i in range(40):
        names.extend((f"velocity_{i}", f"step_{i + 1}"))
    names.append("latent")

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
        first = different[0] + ".f32"
        detail = measure(golden / first, trace / first)
        print("First mismatch:", first, detail.get("error") or detail["first_difference"])
        print("Different tensors:", *different)
    passed = not different
    for name in ("audio.f32", "audio.wav"):
        r = measure(golden / name, trace / name)
        if "error" in r or r["reference"]["length"] != seconds * 48000:
            raise ValueError(f"invalid {seconds}s audio {name}: {r}")
        print(name, "cosine", r["cosine"], "max_abs", r["max_abs"])
        passed &= r["cosine"] >= 0.995 and r["max_abs"] <= 0.20
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--seconds", type=int, default=60, help="expected duration (default 60)")
    args = parser.parse_args()
    raise SystemExit(0 if check(args.golden, args.trace, args.seconds) else 1)
