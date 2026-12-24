import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_kernel(X, Out, D0, HW, BLOCK_D0: tl.constexpr):
    # X is the raw contiguous input (D0, 1, H, W) == (D0, HW) in memory.
    # For each hw position, normalize across D0 (dim 0 after squeeze).
    hw = tl.program_id(0)
    idx = tl.arange(0, BLOCK_D0)
    mask = idx < D0
    v = tl.load(X + idx * HW + hw, mask=mask, other=0.0)
    total = tl.sum(v * v, axis=0)
    inv = tl.rsqrt(total)
    tl.store(Out + idx * HW + hw, v * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x shape (D0, 1, H, W); squeeze -> (D0, H, W), contiguous in memory.
        d0 = x.shape[0]
        h = x.shape[2]
        w = x.shape[3]
        hw = h * w
        out = torch.empty((d0, h, w), dtype=x.dtype, device=x.device)
        _normalize_kernel[(hw,)](x, out, d0, hw, BLOCK_D0=32)
        return out
