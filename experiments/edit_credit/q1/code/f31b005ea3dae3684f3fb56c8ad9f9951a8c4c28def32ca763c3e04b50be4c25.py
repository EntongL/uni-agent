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
    # digamma via asymptotic series for x >= 1:
    # digamma(x) = log(x) - 1/(2x) - sum_{k=1} B_{2k}/(2k x^{2k})
    # Bernoulli: B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    # terms: -1/(12x^2) + 1/(120x^4) - 1/(252x^6) + 1/(240x^8) - 5/(660x^10)
    y = x.to(tl.float64)
    inv = 1.0 / y
    inv2 = inv * inv
    result = (tl.log(y) - 0.5 * inv
              - (1.0 / 12.0) * inv2
              + (1.0 / 120.0) * inv2 * inv2
              - (1.0 / 252.0) * inv2 * inv2 * inv2
              + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
              - (5.0 / 660.0) * inv2 * inv2 * inv2 * inv2 * inv2)
    tl.store(out_ptr + offs, result.to(tl.float32), mask=mask)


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
