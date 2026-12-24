import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_val(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))


@triton.jit
def _dot_partials_kernel(x_ptr, w_ptr, part_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Each program reduces a disjoint chunk of k; writes its partial sum.
    pid = tl.program_id(0)
    k0 = pid * BLOCK_SIZE
    offs = k0 + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    wv = tl.load(w_ptr + offs, mask=m, other=0.0)
    prod = xv * _sign_val(wv)
    tl.store(part_ptr + pid, tl.sum(prod, 0))


@triton.jit
def _reduce_partial_kernel(part_ptr, s_ptr, NP, ACC_BLOCK: tl.constexpr):
    # single small reduction over NP partials -> scalar S
    offs = tl.arange(0, ACC_BLOCK)
    m = offs < NP
    pv = tl.load(part_ptr + offs, mask=m, other=0.0)
    tl.store(s_ptr, tl.sum(pv, 0))


@triton.jit
def _bias_add_kernel(s_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    bv = tl.load(b_ptr + offs, mask=m, other=0.0)
    sbv = _sign_val(bv)
    s = tl.load(s_ptr)
    tl.store(out_ptr + offs, s + sbv, mask=m)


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
        dt = x.dtype

        CB = 64  # chunk block for dot partials
        NP = (N + CB - 1) // CB
        part = torch.empty(NP, device=dev, dtype=dt)
        s = torch.empty(1, device=dev, dtype=dt)
        out = torch.empty(N, device=dev, dtype=dt)

        _dot_partials_kernel[(NP,)](x, weight, part, N, BLOCK_SIZE=_next_pow2(CB))
        _reduce_partial_kernel[(1,)](part, s, NP, ACC_BLOCK=_next_pow2(max(NP, 2)))
        AB = 64
        NB = (N + AB - 1) // AB
        _bias_add_kernel[(NB,)](s, bias, out, N, BLOCK_SIZE=_next_pow2(AB))
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
