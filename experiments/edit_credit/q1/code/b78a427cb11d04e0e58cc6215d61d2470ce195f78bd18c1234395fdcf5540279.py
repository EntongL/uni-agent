import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    # Digamma psi(x) for x > 0 via recurrence to a large argument plus the
    # asymptotic expansion.  All ops are elementwise (scalar) on the block.
    y = x + 8.0
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    psi_y = (
        tl.log(y)
        - 0.5 * inv_y
        - inv_y2 / 12.0
        + (inv_y2 * inv_y2) / 120.0
        - (inv_y2 * inv_y2 * inv_y2) / 252.0
    )
    # psi(x) = psi(x+8) - sum_{i=0}^{7} 1/(x+i)
    psi = (
        psi_y
        - 1.0 / (x + 0.0)
        - 1.0 / (x + 1.0)
        - 1.0 / (x + 2.0)
        - 1.0 / (x + 3.0)
        - 1.0 / (x + 4.0)
        - 1.0 / (x + 5.0)
        - 1.0 / (x + 6.0)
        - 1.0 / (x + 7.0)
    )
    tl.store(Out + offs, psi, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
