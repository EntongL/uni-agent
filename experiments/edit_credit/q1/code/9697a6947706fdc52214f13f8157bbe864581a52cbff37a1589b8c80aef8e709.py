import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, B, OUT, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    ws = tl.where(w > 0, 1.0, tl.where(w < 0, -1.0, 0.0))
    bs = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0))
    dot = tl.sum(x * ws, axis=0)
    res = dot + bs
    tl.store(OUT + offs, res, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )
        self.input_size = input_size

    def forward(self, x):
        N = self.input_size
        BLOCK_SIZE = _next_pow2(N)
        result = torch.empty(N, device=x.device, dtype=x.dtype)
        _fused_kernel[(1,)](
            x,
            self.param_dict["weight"],
            self.param_dict["bias"],
            result,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return result
