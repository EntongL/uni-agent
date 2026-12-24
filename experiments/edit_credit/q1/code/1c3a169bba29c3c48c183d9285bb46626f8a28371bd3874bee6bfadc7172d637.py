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
    # Digamma via asymptotic expansion (valid for x > 0):
    # psi(x) ~ ln(x) - 1/(2x) - sum_{k>=1} B_{2k} / (2k x^{2k})
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    series = (
        1.0 / 6.0
        - 1.0 / 30.0 * inv_x2
        + 1.0 / 42.0 * inv_x2 * inv_x2
        - 1.0 / 30.0 * inv_x2 * inv_x2 * inv_x2
        + 5.0 / 66.0 * inv_x2 * inv_x2 * inv_x2 * inv_x2
        - 691.0 / 2730.0 * inv_x2 * inv_x2 * inv_x2 * inv_x2 * inv_x2
    )
    y = tl.log(x) - 0.5 * inv_x - series
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
