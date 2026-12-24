import torch
import triton
import triton.language as tl


@triton.jit
def _neg_expm1_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # Compute out = expm1(-x) = exp(-x) - 1 elementwise.
    # Use a small-magnitude Taylor series for accuracy near zero (where
    # exp(-x) - 1 suffers cancellation), matching torch.expm1 behaviour.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask, other=0.0)

    t = -x  # argument to expm1
    small = tl.abs(t) < 0.5
    # expm1(t) via Taylor series: t + t^2/2 + t^3/6 + t^4/24 + t^5/120
    t2 = t * t
    series = t * (1.0 + t * (0.5 + t * (1.0 / 6.0 + t * (1.0 / 24.0 + t * (1.0 / 120.0 + t * (1.0 / 720.0))))))
    direct = tl.exp(t) - 1.0
    y = tl.where(small, series, direct)
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_expm1_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
