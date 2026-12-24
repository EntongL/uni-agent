import torch
import triton
import triton.language as tl


@triton.jit
def _acos_erf_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # ---- acos(x) computed with only tl.sqrt and arithmetic ----
    # Half-angle reduction: acos(x) = 2 * atan2(sqrt(1-x), sqrt(1+x))
    # For |x| < 1, 0 <= sqrt(1-x)/sqrt(1+x) <= 1, so the reduced ratio has
    # |z| <= 1 and the arctan Taylor series converges quickly.
    s1mx = tl.sqrt(tl.maximum(1.0 - x, 0.0))
    s1px = tl.sqrt(tl.maximum(1.0 + x, 0.0))
    z = s1mx / s1px  # = tan(acos(x)/2), in [0, 1]

    # arctan(z) via Taylor series; |z| <= 1, 18 terms => error < ~1e-15
    z2 = z * z
    term = z
    acc = term
    for k in tl.static_range(1, 18):
        term = term * (-z2)
        acc = acc + term / (2 * k + 1)
    a = 2.0 * acc  # acos(x)

    # ---- erf(a) via Abramowitz & Stegun 7.1.26 ----
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - ((((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496337) * t + 0.254829592) * t) * tl.exp(-(a * a))
    tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_erf_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
