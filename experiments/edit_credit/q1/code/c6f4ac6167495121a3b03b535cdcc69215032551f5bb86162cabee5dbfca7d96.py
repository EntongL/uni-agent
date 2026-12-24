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
    # digamma via recurrence + asymptotic expansion
    # m = max(0, 8 - floor(x)), so y = x + m >= 8
    m = tl.maximum(8 - tl.floor(x).to(tl.int32), 0).to(tl.float32)
    y = x + m
    # Asymptotic: psi(y) ~ ln(y) - 1/(2y) - 1/(12y^2) + 1/(120y^4) - 1/(252y^6)
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    psi_y = tl.log(y) - 0.5 * inv_y - inv_y2 / 12.0 + inv_y2 * inv_y2 / 120.0 - inv_y2 * inv_y2 * inv_y2 / 252.0
    # Subtract recurrence terms: sum_{k=0}^{m-1} 1/(x + k)
    # Unroll manually since m <= 8
    subtract = tl.zeros([BLOCK], dtype=tl.float32)
    subtract += tl.where(m > 0, 1.0 / (x + 0), 0.0)
    subtract += tl.where(m > 1, 1.0 / (x + 1), 0.0)
    subtract += tl.where(m > 2, 1.0 / (x + 2), 0.0)
    subtract += tl.where(m > 3, 1.0 / (x + 3), 0.0)
    subtract += tl.where(m > 4, 1.0 / (x + 4), 0.0)
    subtract += tl.where(m > 5, 1.0 / (x + 5), 0.0)
    subtract += tl.where(m > 6, 1.0 / (x + 6), 0.0)
    subtract += tl.where(m > 7, 1.0 / (x + 7), 0.0)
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
