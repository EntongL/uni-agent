import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    # GELU (erf form) matches torch.nn.functional.gelu default, in float64
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.70710678118654752440))
    local = tl.sum(gelu)
    tl.atomic_add(out_ptr, local)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.zeros((), device=x.device, dtype=torch.float64)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _gelu_sum_kernel[grid](x, out, numel, BLOCK=BLOCK, num_warps=4)
        return out.to(x.dtype)
