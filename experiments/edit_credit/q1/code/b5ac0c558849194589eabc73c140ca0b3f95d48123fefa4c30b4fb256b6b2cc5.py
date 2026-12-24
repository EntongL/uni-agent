import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.erf(x)
    tl.store(out_ptr + offs, y, mask=mask)


def _launch_erf(x):
    numel = x.numel()
    out = torch.empty_like(x)
    BLOCK = 8192
    grid = (triton.cdiv(numel, BLOCK),)
    _erf_kernel[grid](x, out, numel, BLOCK=BLOCK, num_warps=8)
    return out


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode=mode)

    def forward(self, x):
        x = self.upsample(x)
        return _launch_erf(x)
