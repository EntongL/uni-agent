import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via series: psi(x) for x > 0
    # Use reflection/shift to bring x into a good range, then series expansion
    # psi(x) = psi(x + n) - sum_{k=0}^{n-1} 1/(x + k)
    # Shift x up by large n to make x large, then use asymptotic expansion
    n = 8
    y = x + n.to(tl.float32)
    # Asymptotic: psi(y) ~ log(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4) - 1/(252 y^6)
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    result = tl.log(y) - 0.5 * inv_y - (1.0 / 12.0) * inv_y2 \
        + (1.0 / 120.0) * inv_y2 * inv_y2 - (1.0 / 252.0) * inv_y2 * inv_y2 * inv_y2
    # Subtract the shift terms: psi(x) = psi(x+n) - sum_{k=0}^{n-1} 1/(x+k)
    for k in tl.static_range(n):
        result = result - 1.0 / (x + k.to(tl.float32))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _digamma_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
