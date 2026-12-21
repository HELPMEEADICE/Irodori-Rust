"""Replay unmasked RF Q/K/V on the local GPU with PyTorch Efficient SDPA."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    layers = [i for i in range(12) if (args.trace / f"attn_q_{i}.f32").is_file()]
    if not layers or any((args.trace / f"attn_valid_{i}.f32").exists() for i in layers):
        parser.error("need an unmasked RF trace")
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
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            y.transpose(1, 2).contiguous().float().cpu().numpy().tofile(
                args.out / f"attn_y_{i}.f32"
            )


if __name__ == "__main__":
    main()
