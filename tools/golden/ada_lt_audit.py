"""Offline BF16 accumulation audit for the first ModernBERT QKV projection.

The two traces must have identical normalized inputs and use the same weights.
Agreement on this tensor does not establish a hardware arithmetic specification.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from safetensors import safe_open


def bf16(x):
    u = x.view("<u4")
    return ((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000).view("<f4")


def load(root, name, width):
    raw = np.fromfile(root / (name + ".f32"), dtype="<f4").reshape(-1, width)
    if not raw.size or not np.isfinite(raw).all() or not np.array_equal(raw, bf16(raw)):
        raise ValueError(f"expected finite BF16 {name}")
    return raw


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def accumulate(products, group, bits):
    """Align the products and the previous accumulator at a shared exponent.

    BF16 products fit exactly in FP32 for these inputs. Use binary64 to hold
    the signed integer sum, then truncate the accumulator to 24 significant
    bits before proceeding to the next group. Round to BF16 only at the end.
    """
    acc = np.zeros(len(products), dtype=np.float32)
    for start in range(0, products.shape[1], group):
        v = products[:, start:start + group]
        largest = np.maximum(np.abs(v).max(axis=1), np.abs(acc))
        exponent = np.frexp(largest)[1]
        scale = np.ldexp(np.float64(1), bits - exponent)
        total = (np.trunc(v * scale[:, None]).sum(axis=1) + np.trunc(acc * scale)) / scale
        rounded = total.astype(np.float32)
        acc = np.where(np.abs(rounded) > np.abs(total), np.nextafter(rounded, np.float32(0)), rounded)
    return bf16(acc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sm89", type=Path)
    parser.add_argument("sm120", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    path = args.models / "Irodori-TTS-v5-Small/model.safetensors"
    with safe_open(path, framework="np") as f:
        w = f.get_tensor("pretrained_text_backbone.backbone.layers.0.attn.Wqkv.weight")
    if w.shape != (2304, 768) or w.dtype != np.float32 or not np.isfinite(w).all():
        parser.error("expected the original FP32 ModernBERT Wqkv weight")
    w = bf16(w)
    x = load(args.sm89, "text_attn_norm_0", w.shape[1])
    if digest(x) != digest(load(args.sm120, "text_attn_norm_0", w.shape[1])):
        parser.error("the pre-projection tensors differ")
    refs = [load(root, "text_qkv_0", w.shape[0]) for root in (args.sm89, args.sm120)]
    if any(y.shape[0] != x.shape[0] for y in refs):
        parser.error("inconsistent input and output row counts")
    print("normalized", digest(x), "weight_bf16_as_f32", digest(w))
    print("sm89", digest(refs[0]), "sm120", digest(refs[1]))
    diff = np.count_nonzero(refs[0].view("<u4") != refs[1].view("<u4"))
    print(f"cross-device differences: {diff}/{refs[0].size}")
    print("group,bits,values,mismatch_sm89,mismatch_sm120,sha256")
    for group, bits in [(8, 25), (16, 26), (8, 26), (16, 25)]:
        result = np.empty_like(refs[0])
        for row in range(len(x)):
            result[row] = accumulate(x[row] * w, group, bits)
        counts = [np.count_nonzero(result.view("<u4") != y.view("<u4")) for y in refs]
        print(group, bits, result.size, *counts, digest(result), sep=",", flush=True)


if __name__ == "__main__":
    main()
