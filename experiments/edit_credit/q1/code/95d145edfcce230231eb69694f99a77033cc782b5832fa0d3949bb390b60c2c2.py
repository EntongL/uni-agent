import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tsign(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))


@triton.jit
def _dot_reduce_kernel(X, W, out, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    w = tl.load(W + offs, mask=mask, other=0.0)
    w = _tsign(w)
    acc = tl.sum(x * w, axis=0)
    tl.store(out, acc)


@triton.jit
def _add_bias_kernel(SRC, B, out, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    scalar = tl.load(SRC)
    b = tl.load(B + offs, mask=mask)
    b = _tsign(b)
    tl.store(out + offs, scalar + b, mask=mask)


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
        x = x.contiguous()
        weight = self.param_dict["weight"].contiguous()
        bias = self.param_dict["bias"].contiguous()

        dot_buf = torch.empty(1, device=x.device, dtype=x.dtype)
        out = torch.empty(N, device=x.device, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(N)
        _dot_reduce_kernel[(1,)](x, weight, dot_buf, N, BLOCK_SIZE=BLOCK)
        _add_bias_kernel[(triton.cdiv(N, 256),)](dot_buf, bias, out, N, BLOCK_SIZE=256)
        return out
