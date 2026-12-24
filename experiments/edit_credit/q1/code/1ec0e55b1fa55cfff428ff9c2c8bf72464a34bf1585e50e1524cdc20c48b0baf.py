import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, B, C, H, W, DIM,
                        BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    acc = float('-inf')
    for k in range(0, B):
        base = (k * C + i) * H + j
        for off in range(0, H, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            ptr = base + idx * W
            tile = tl.load(X + ptr, mask=idx < H, other=float('-inf'))
            acc = tl.maximum(acc, tl.max(tile))
    tl.store(Out + i * W + j, acc)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((C, W), device=x.device, dtype=torch.float32)
        BLOCK = 128
        grid = (C, W)
        _max_einsum_kernel[grid](
            x, out, B, C, H, W, self.dim,
            BLOCK=BLOCK,
        )
        return out
