import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_isinf_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    # subtract max; -inf - (-inf) = nan, guard by replacing -inf with 0 in exp
    exp = tl.exp(x - x_max)
    # if x was -inf, exp is 0 (exp(-inf)=0); nan only if x_max was -inf
    denom = tl.sum(exp, axis=0)
    # guard division
    denom_safe = tl.where(denom == 0, 1.0, denom)
    result = exp / denom_safe
    out = tl.isinf(result)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        # softmax over last dim (dim=1 for 2D; reference uses dim=1)
        # For general: flatten to 2D with last dim as N
        if ndim == 2:
            M, N = shape[0], shape[1]
            x2 = x.view(M, N)
        else:
            N = shape[-1]
            M = x.numel() // N
            x2 = x.view(M, N)
        out = torch.empty_like(x2)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_isinf_kernel[(M,)](x2, out, N, BLOCK_N=BLOCK_N)
        return out.view(shape)
