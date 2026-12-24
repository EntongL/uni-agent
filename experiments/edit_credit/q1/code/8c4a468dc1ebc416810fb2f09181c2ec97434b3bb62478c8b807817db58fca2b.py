import torch
import triton
import triton.language as tl


@triton.jit
def _expm1(x):
    # Numerically stable expm1 using only native tl ops (libdevice extra funcs
    # lower to None on this NPU/sandbox backend). |x|<0.5 -> compensated Taylor
    # (avoids 1+x catastrophic cancellation); else exp(x)-1 which is accurate
    # because the magnitude is O(1) or larger there (no cancellation loss).
    ax = tl.abs(x)
    # P(x) = 1 + x/2 + x^2/6 + x^3/24 + x^4/120 + x^5/720 + x^6/5040 via Horner:
    # P = ((((((c6*x + c5)*x + c4)*x + c3)*x + c2)*x + c1)*x + c0)
    poly = 1.0 / 5040.0
    poly = poly * x + 1.0 / 720.0
    poly = poly * x + 1.0 / 120.0
    poly = poly * x + 1.0 / 24.0
    poly = poly * x + 1.0 / 6.0
    poly = poly * x + 1.0 / 2.0
    poly = poly * x + 1.0
    small = x * poly  # x + x^2/2 + x^3/6 + x^4/24 + x^5/120 + x^6/720 + x^7/5040
    large = tl.exp(x) - 1.0
    return tl.where(ax < 0.5, small, large)


@triton.jit
def _expm1_erf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    e = _expm1(x)
    r = tl.erf(e)
    tl.store(OUT + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE: tl.constexpr = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _expm1_erf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
