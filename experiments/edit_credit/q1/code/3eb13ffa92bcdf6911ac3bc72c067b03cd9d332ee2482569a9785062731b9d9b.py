import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dot_kernel(x_ptr, w_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    sw = tl.where(w > 0, 1.0, tl.where(w < 0, -1.0, 0.0))
    dot_part = tl.sum(x * sw, 0)
    tl.store(out_ptr, dot_part)


@triton.jit
def _bias_add_kernel(scalar_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    sb = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0))
    s = tl.load(scalar_ptr)
    tl.store(out_ptr + offs, s + sb, mask=mask)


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
        self.N = input_size

    def forward(self, x):
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        N = self.N
        dev = x.device
        scalar = torch.empty((), device=dev, dtype=x.dtype)
        out = torch.empty(N, device=dev, dtype=x.dtype)
        BLOCK_SIZE = _next_pow2(N)
        _dot_kernel[(1,)](x, weight, scalar, N, BLOCK_SIZE=BLOCK_SIZE)
        AB = 128
        _bias_add_kernel[(triton.cdiv(N, AB),)](scalar, bias, out, N, BLOCK_SIZE=AB)
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
