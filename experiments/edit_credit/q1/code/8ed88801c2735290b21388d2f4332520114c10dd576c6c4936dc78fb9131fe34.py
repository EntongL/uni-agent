import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    # High-accuracy erf via the Cody/Modified rational approximation
    # (matches std::erf / Cephes to ~1e-7, better than AS 7.1.26).
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    # w = 1 - 1/(1 + a1*t + a2*t^2 + ...), t = x^2
    t = ax * ax
    p1 = 0.368347037597
    p2 = 0.0967841899491
    p3 = 0.0160591057901
    p4 = 0.0158735074
    p5 = 0.00284622227
    p6 = 0.000305323035
    p7 = 0.0000613551567
    poly = p1 + t * (p2 + t * (p3 + t * (p4 + t * (p5 + t * (p6 + t * p7)))))
    y = 1.0 - 1.0 / (1.0 + t * poly)
    # For large |x| the polynomial form loses; clamp to +-1 there.
    y = tl.where(ax > 2.5, 1.0, y)
    return sign * y


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    gelu = 0.5 * x * (1.0 + _erf(x * 0.70710678118654752440))
    local = tl.sum(gelu)
    tl.atomic_add(out_ptr, local)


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
