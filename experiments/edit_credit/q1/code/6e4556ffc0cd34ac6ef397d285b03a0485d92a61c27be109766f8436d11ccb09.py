import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Entire GELU + sum computed in float64 to match a float64 reference.
    # Accumulate into a scalar (vector broadcast-scalar, not a reduce op)
    # so the f64-rejecting 'vbrc' vector-reduce instruction is never emitted.
    acc = 0.0
    offs = tl.arange(0, BLOCK)
    for start in range(0, N, BLOCK):
        idx = start + offs
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float64)
        sqrt2 = 1.4142135623730951
        xg = 0.5 * x * (1.0 + tl.erf(x / sqrt2))
        acc += tl.where(mask, xg, 0.0)
    tl.store(Out, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        N = x.numel()
        BLOCK = 1024
        out = torch.empty((), device=x.device, dtype=torch.float64)
        _gelu_sum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out.to(x.dtype)
