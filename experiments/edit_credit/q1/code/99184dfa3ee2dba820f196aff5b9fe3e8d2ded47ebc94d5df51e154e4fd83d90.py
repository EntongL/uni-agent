import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via Euler-Maclaurin / asymptotic expansion for x > 0
    # Use reflection: digamma(x) for x>0.
    # Asymptotic series: digamma(z) ~ ln(z) - 1/(2z) - sum B_{2k}/(2k z^{2k})
    # For small x, use recurrence to shift x up.
    # Shift: while x < 8, digamma(x) = digamma(x+1) - 1/x
    result = tl.zeros([BLOCK], dtype=tl.float32)
    xx = x
    # shift up
    for _ in tl.static_range(8):
        small = xx < 8.0
        # only apply where needed; use where to avoid div by zero
        inv = tl.where(small, 1.0 / xx, 0.0)
        result = result - inv
        xx = xx + 1.0
    # now xx >= 8, asymptotic
    z = xx
    result = result + (tl.log(z) - 0.5 / z)
    # Bernoulli-based terms: -B2/(2 z^2) - B4/(4 z^4) ...
    # B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    inv_z2 = 1.0 / (z * z)
    poly = (1.0 / 6.0) - (1.0 / 30.0) * inv_z2 + (1.0 / 42.0) * inv_z2 * inv_z2 \
        - (1.0 / 30.0) * inv_z2 * inv_z2 * inv_z2 + (5.0 / 66.0) * inv_z2 * inv_z2 * inv_z2 * inv_z2
    result = result - poly * inv_z2
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
