import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    x = tl.abs(x)
    # Use recurrence: psi(x) = psi(x+N) - sum_{k=0}^{N-1} 1/(x+k)
    # Shift x up by N so the asymptotic series is very accurate.
    N = 10
    # Compute sum_{k=0}^{N-1} 1/(x+k)
    k = tl.arange(0, N)
    shift_sum = tl.sum(1.0 / (x + k), axis=0)
    y = x + N
    # Asymptotic series for psi(y) where y >= 11:
    # psi(y) = log(y) - 1/(2y) - 1/(12y^2) + 1/(120y^4) - 1/(252y^6)
    inv = 1.0 / y
    inv2 = inv * inv
    result = (tl.log(y) - 0.5 * inv
              - (1.0 / 12.0) * inv2
              + (1.0 / 120.0) * inv2 * inv2
              - (1.0 / 252.0) * inv2 * inv2 * inv2) - shift_sum
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
