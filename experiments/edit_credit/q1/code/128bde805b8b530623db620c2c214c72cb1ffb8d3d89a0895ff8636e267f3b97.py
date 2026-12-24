import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(X, OUT,
                ERF_SCALE,
                N,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    # torch.erf(x * erf_scale)
    z = x * ERF_SCALE
    out = tl.math.erf(z)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        y = torch.pow(x, self.power_factor).contiguous()
        out = torch.empty_like(y)
        N = y.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _erf_kernel[grid](y, out, float(self.erf_scale), N,
                          BLOCK_SIZE=BLOCK_SIZE)
        return out
