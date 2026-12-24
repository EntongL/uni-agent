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
    # digamma via series expansion: psi(x) ~ ln(x) - 1/(2x) - sum_{k=1}^{N} B_{2k}/(2k x^{2k})
    # Use a numerical approximation valid for x > 0.
    # For small x use recurrence to shift to large argument.
    # Simple approach: use the asymptotic expansion after shifting.
    # digamma(x) = digamma(x + m) - sum_{k=0}^{m-1} 1/(x + k)
    # Choose m so that x + m >= 8, then use asymptotic series.
    # m = max(0, 8 - floor(x))
    m = tl.maximum(8 - tl.floor(x).to(tl.int32), 0).to(tl.float32)
    # Shift: y = x + m
    y = x + m
    # Asymptotic: psi(y) ~ ln(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4) - 1/(252 y^6)
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    psi_y = tl.log(y) - 0.5 * inv_y - inv_y2 / 12.0 + inv_y2 * inv_y2 / 120.0 - inv_y2 * inv_y2 * inv_y2 / 252.0
    # Subtract the recurrence terms: sum_{k=0}^{m-1} 1/(x + k)
    # m is at most 8, so loop unroll
    k = 0
    subtract = tl.zeros((), dtype=tl.float32)
    while k < 8:
        cond = (k < m)
        term = tl.where(cond, 1.0 / (x + k), 0.0)
        subtract += term
        k += 1
    result = psi_y - subtract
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
