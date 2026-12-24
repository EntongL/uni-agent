import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tsign(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0)).to(v.dtype)


@triton.jit
def _sign_dot_bias_kernel(X, W, B, OUT, N, BLOCK_SIZE: tl.constexpr):
    # X: (N,), W: (N,), B: (N,), OUT: (N,)
    # out = dot(sign(x), sign(w)) + sign(b)   [scalar dot + vector]
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    x = tl.load(X + idx, mask=mask)
    w = tl.load(W + idx, mask=mask)
    sx = _tsign(x)
    sw = _tsign(w)
    dot = tl.sum(sx * sw, 0)  # scalar
    b = tl.load(B + idx, mask=mask)
    sb = _tsign(b)
    out = dot + sb
    tl.store(OUT + idx, out, mask=mask)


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
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        N = x.shape[0]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _sign_dot_bias_kernel[(1,)](x, weight, bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
