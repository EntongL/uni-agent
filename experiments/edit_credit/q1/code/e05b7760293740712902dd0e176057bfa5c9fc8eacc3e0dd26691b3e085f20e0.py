import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_softplus_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # Softplus default: beta=1, threshold=20. log1p(exp(x)) when x < 20 else x.
    # Use numerically-stable logsumexp form: softplus(x) = max(x,0) + log1p(exp(-abs(x)))
    # But reference uses threshold branch. Match torch exactly:
    xp = tl.exp(x)
    lp = tl.log(1.0 + xp)
    soft = tl.where(x < 20.0, lp, x)
    y = tl.sin(soft)
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sin_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
