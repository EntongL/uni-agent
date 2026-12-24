import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_kernel(X, Out, D0, HW, BLOCK_D0: tl.constexpr):
    # X is (D0, HW) contiguous. For each hw position, normalize across D0.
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
        x = torch.squeeze(x)
        d0 = x.shape[0]
        hw = x.shape[1] * x.shape[2]
        x2 = x.reshape(d0, hw)
        out = torch.empty_like(x2)
        _normalize_kernel[(hw,)](x2, out, d0, hw, BLOCK_D0=32)
        return out.reshape(x.shape)
