import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # Compute GELU in float64 for near-exact erf; downcast to float32 only
    # when storing the partial (avoids unsupported vector float->double casts).
    xd = x.to(tl.float64)
    gelu = 0.5 * xd * (1.0 + tl.math.erf(xd * 0.70710678118654752440))
    local = tl.sum(gelu)
    tl.atomic_add(out_ptr, local.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.zeros((), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _gelu_sum_kernel[grid](x, out, numel, BLOCK=BLOCK, num_warps=4)
        return out
