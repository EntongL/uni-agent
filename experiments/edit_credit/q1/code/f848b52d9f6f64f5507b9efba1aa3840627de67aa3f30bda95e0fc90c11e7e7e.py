import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_bias_kernel(X, W, B, OUT, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    # torch.sign: 0 -> 0, >0 -> 1, <0 -> -1
    sw = tl.where(w > 0, 1.0, tl.where(w < 0, -1.0, 0.0))
    sb = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0))
    # dot(x, sign(w)) -> scalar, then broadcast + sign(bias)
    prod = x * sw
    s = tl.sum(prod, axis=0)
    res = s + sb
    tl.store(OUT + offs, res, mask=mask)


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
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _sign_bias_kernel[(1,)](x, weight, bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
