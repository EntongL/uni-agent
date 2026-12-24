import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _t_sign(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))


@triton.jit
def _zero_kernel(buf_ptr):
    tl.store(buf_ptr, 0.0)


@triton.jit
def _dot_partial_kernel(x_ptr, w_ptr, acc_ptr, N, DB: tl.constexpr):
    # each program handles a contiguous DB tile of the dot, atomic-accumulates
    base = tl.program_id(0) * DB
    offs = base + tl.arange(0, DB)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    sw = _t_sign(w)
    part = tl.sum(x * sw)
    tl.atomic_add(acc_ptr, part)


@triton.jit
def _bias_add_kernel(acc_ptr, bias_ptr, out_ptr, N, OB: tl.constexpr):
    base = tl.program_id(0) * OB
    offs = base + tl.arange(0, OB)
    mask = offs < N
    dot = tl.load(acc_ptr)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    sb = _t_sign(b)
    res = dot + sb
    tl.store(out_ptr + offs, res, mask=mask)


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
        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()

        dev = x.device
        out = torch.empty_like(bias)
        acc = torch.zeros((), device=dev, dtype=bias.dtype)

        DB = 32
        OB = 32
        grid_dot = (triton.cdiv(N, DB),)
        grid_out = (triton.cdiv(N, OB),)

        _zero_kernel[(1,)](acc)
        _dot_partial_kernel[grid_dot](x, weight, acc, N, DB=DB)
        _bias_add_kernel[grid_out](acc, bias, out, N, OB=OB)
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
