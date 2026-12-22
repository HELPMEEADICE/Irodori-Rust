"""Replay compact RF Q/K/V on the local GPU with PyTorch Efficient SDPA."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def output(q, k, v, mask):
    y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return y.transpose(1, 2).contiguous().float().cpu().numpy().ravel()


def restore(q, k, v, valid):
    # Keep the original key positions, including holes in a 64-key tile.
    mask = torch.as_tensor(valid, device=q.device)

    def expand(x):
        dense = x.new_zeros((1, valid.size, 20, 64))
        dense[:, mask] = x.transpose(1, 2)
        return dense.transpose(1, 2)

    return output(q, expand(k), expand(v), mask.view(1, 1, 1, -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--masks", type=Path, help="capture.py Golden for a first branch with "
                        "internal mask gaps; emit compact and masked outputs for masked.rs")
    args = parser.parse_args()
    layers = [i for i in range(12) if (args.trace / f"attn_q_{i}.f32").is_file()]
    if not layers or any((args.trace / f"attn_valid_{i}.f32").exists() for i in layers):
        parser.error("need an unmasked RF trace")
    if args.masks:
        import audit_masks
        valid = audit_masks.layout(args.masks)
        noise = (args.masks / "noise.f32").read_bytes()
        rows = len(noise) // (32 * 4)
        if (args.trace / "noise.f32").read_bytes() != noise:
            parser.error("trace and Golden have different initial noise")
        # masked.rs accepts only gaps followed by at least one valid key.
        trimmed = valid[:np.flatnonzero(valid)[-1] + 1]
        if trimmed.all():
            parser.error("no internal mask gaps")
    args.out.mkdir(parents=True, exist_ok=False)
    print(torch.__version__, torch.cuda.get_device_name())

    def read(name, layer):
        path = args.trace / f"attn_{name}_{layer}.f32"
        x = torch.from_numpy(np.fromfile(path, "<f4")).cuda()
        if not torch.isfinite(x).all() or not torch.equal(x, x.bfloat16().float()):
            raise ValueError(f"{path.name} is not finite BF16")
        shutil.copyfile(path, args.out / path.name)
        return x.bfloat16().view(1, -1, 20, 64).transpose(1, 2)

    with torch.inference_mode(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for i in layers:
            q, k, v = (read(name, i) for name in "qkv")
            mask = torch.ones((1, 1, 1, k.size(2)), device="cuda", dtype=torch.bool)
            y = output(q, k, v, mask)
            if args.masks:
                if q.size(2) != rows or k.size(2) != valid.sum() or k.shape != v.shape:
                    parser.error(f"mask and trace dimensions disagree at layer {i}")
                dense = restore(q, k, v, valid)
                if valid.size != trimmed.size and audit_masks.differences(
                        dense, restore(q, k, v, trimmed)):
                    raise ValueError(f"trailing padding changes SDPA at layer {i}")
                trimmed.astype("<f4").tofile(args.out / f"attn_valid_{i}.f32")
                y.tofile(args.out / f"attn_compact_y_{i}.f32")
                observed = audit_masks.read(args.trace, f"attn_y_{i}")
                print(f"layer {i} trace vs compact {audit_masks.differences(observed, y)} "
                      f"vs masked {audit_masks.differences(observed, dense)}")
                y = dense
            y.tofile(args.out / f"attn_y_{i}.f32")


if __name__ == "__main__":
    main()
