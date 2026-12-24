import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_hardshrink_kernel(x_ptr, out_ptr, S0, S1, S2, S3, N, BLOCK: tl.constexpr):
    # x shape: (S0, S1, S2, S3); cumsum along dim=2 (size S2=N)
    # each program handles one (i0, i1, i3) slice, cumsum over the S2 axis
    i0 = tl.program_id(0)
    i1 = tl.program_id(1)
    i3 = tl.program_id(2)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    base = i0 * S0 * S1 * S2 + i1 * S1 * S2 + i3
    ptr = x_ptr + base + offs * S3
    x = tl.load(ptr, mask=mask, other=0.0)
    c = tl.cumsum(x, axis=0)
    c = tl.where(tl.abs(c) > 0.5, c, 0.0)
    tl.store(out_ptr + base + offs * S3, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0, s1, s2, s3 = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(s2)
        grid = (s0, s1, s3)
        _cumsum_hardshrink_kernel[grid](x, out, s0, s1, s2, s3, s2, BLOCK=BLOCK)
        return out
