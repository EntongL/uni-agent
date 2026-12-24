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
    # digamma: psi(x) for x > 0
    # Shift up by 8, use asymptotic expansion, then subtract shift terms
    y = x + 8.0
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    result = tl.log(y) - 0.5 * inv_y - (1.0 / 12.0) * inv_y2 \
        + (1.0 / 120.0) * inv_y2 * inv_y2 - (1.0 / 252.0) * inv_y2 * inv_y2 * inv_y2
    # psi(x) = psi(x+8) - sum_{k=0}^{7} 1/(x+k)
    result = result - 1.0 / (x + 0.0)
    result = result - 1.0 / (x + 1.0)
    result = result - 1.0 / (x + 2.0)
    result = result - 1.0 / (x + 3.0)
    result = result - 1.0 / (x + 4.0)
    result = result - 1.0 / (x + 5.0)
    result = result - 1.0 / (x + 6.0)
    result = result - 1.0 / (x + 7.0)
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
