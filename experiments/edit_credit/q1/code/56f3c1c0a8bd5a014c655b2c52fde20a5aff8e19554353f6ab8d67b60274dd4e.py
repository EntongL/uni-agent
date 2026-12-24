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
    # Digamma via recurrence shift + asymptotic expansion
    # psi(x) = psi(x+N) - sum_{i=0}^{N-1} 1/(x+i)
    # Use N=20 for excellent convergence
    N: tl.constexpr = 20
    y = x + N
    corr = tl.zeros_like(x)
    for i in tl.static_range(N):
        corr = corr + 1.0 / (x + i)
    # Asymptotic series: psi(y) ~ ln(y) - 1/(2y) - sum_{k=1} B_{2k}/(2k * y^{2k})
    # B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730
    # Terms: -B2/(2y^2) + B4/(4y^4) - B6/(6y^6) + B8/(8y^8) - B10/(10y^10) + B12/(12y^12)
    # = -1/(12y^2) + 1/(120y^4) - 1/(252y^6) + 1/(240y^8) - 1/(330y^10) + 691/(32760y^12)
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    result = tl.log(y) - 0.5 * inv_y
    result = result - (1.0 / 12.0) * inv_y2
    result = result + (1.0 / 120.0) * inv_y2 * inv_y2
    result = result - (1.0 / 252.0) * inv_y2 * inv_y2 * inv_y2
    result = result + (1.0 / 240.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2
    result = result - (1.0 / 330.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    result = result + (691.0 / 32760.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    result = result - corr
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
