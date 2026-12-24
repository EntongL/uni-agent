import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    stride = npg * BLOCK
    off = pid * BLOCK
    while off < N:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(x_ptr + idx, mask=mask)
        tl.store(out_ptr + idx, tl.math.erf(x), mask=mask)
        off += stride


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode=mode)

    def forward(self, x):
        up = self.upsample(x)
        out = torch.empty_like(up)
        N = up.numel()
        BLOCK = 1024
        _erf_kernel[(256,)](up, out, N, BLOCK=BLOCK)
        return out
