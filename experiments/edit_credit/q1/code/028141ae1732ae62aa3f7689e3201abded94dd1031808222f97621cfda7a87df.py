import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_addcmul_kernel(X, W, B, OUT,
                            N,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)
    sm = e / s
    w = tl.load(W + row * N + offs, mask=mask, other=0.0)
    b = tl.load(B + row * N + offs, mask=mask, other=0.0)
    out = sm + w * b
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, input_shape, weight_shape, bias_shape):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, input):
        x = input.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_addcmul_kernel[(M,)](x, self.weight, self.bias, out, N,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
