import math

import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(x_ptr, logp_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    lp = tl.load(logp_ptr)
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xf = tl.load(x_ptr + offsets, mask=mask)
    cf = tl.cos(xf)
    r32 = tl.math.exp2f(cf.to(tl.float32) * lp)
    tl.store(out_ptr + offsets, r32, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = power
        self._logp = torch.tensor(power * math.log(2.0), dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous().to(torch.float32)
        out = torch.empty_like(xf)
        n = xf.numel()
        lp = self._logp.to(device=xf.device, dtype=torch.float32).contiguous()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _cos_pow_kernel[grid](xf, lp, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.to(x.dtype)
