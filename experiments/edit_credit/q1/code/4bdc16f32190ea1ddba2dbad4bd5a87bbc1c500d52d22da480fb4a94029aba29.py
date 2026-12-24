import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dot_kernel(x_ptr, w_ptr, s_ptr, N, DOT_BLOCK: tl.constexpr):
    acc = tl.zeros((DOT_BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in tl.range(0, N, DOT_BLOCK):
        offs = start + tl.arange(0, DOT_BLOCK)
        m = offs < N
        xv = tl.load(x_ptr + offs, mask=m, other=0.0)
        wv = tl.load(w_ptr + offs, mask=m, other=0.0)
        sw = tl.where(wv > 0, 1.0, tl.where(wv < 0, -1.0, 0.0))
        acc += xv * sw
    tl.store(s_ptr, tl.sum(acc, 0))


@triton.jit
def _bias_add_kernel(s_ptr, b_ptr, out_ptr, N, ELEM_BLOCK: tl.constexpr):
    offs = tl.arange(0, ELEM_BLOCK)
    m = offs < N
    b = tl.load(b_ptr + offs, mask=m, other=0.0)
    sb = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0))
    s = tl.load(s_ptr)
    tl.store(out_ptr + offs, s + sb, mask=m)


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
        DB = _next_pow2(max(N, 2))
        EB = _next_pow2(max(N, 2))
        _dot_kernel[(1,)](x, weight, scalar, N, DOT_BLOCK=DB)
        _bias_add_kernel[(1,)](scalar, bias, out, N, ELEM_BLOCK=EB)
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
