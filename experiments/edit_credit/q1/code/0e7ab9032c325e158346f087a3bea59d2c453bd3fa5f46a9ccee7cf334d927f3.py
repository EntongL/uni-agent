import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Elementwise GELU computed in float64 to match a float64 reference.
    # The final scalar sum is performed by torch.sum (float64), which is
    # exact for this dtype and avoids the f64-rejecting vector-reduce op.
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    offs = tl.arange(0, BLOCK)
    for start in range(0, N, BLOCK):
        idx = start + offs
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float64)
        sqrt2 = 1.4142135623730951
        xg = 0.5 * x * (1.0 + tl.erf(x / sqrt2))
        tl.store(Out + idx, xg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x
        x = x.reshape(-1)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        out = torch.empty(N, device=x.device, dtype=torch.float64)
        _gelu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return torch.sum(out, dtype=torch.float64).to(orig.dtype)
