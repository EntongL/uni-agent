import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool1d_kernel(x_ptr, p_ptr, C, L, Lp):
    # One scalar program per output element. No vector tile => nothing for the
    # Ascend auto-bind-sub-block / auto-multi-buffer passes to reassociate.
    # out element p -> (n, c, o); pooled mean of input taps (2o, 2o+1).
    p = tl.program_id(0)
    o = p % Lp
    t = p // Lp
    c = t % C
    n = t // C
    in_base = (n * C + c) * L
    i0 = in_base + 2 * o
    x0 = tl.load(x_ptr + i0)
    x1 = tl.load(x_ptr + i0 + 1)
    # mean via two scaled FMAs (reassociation-resistant), == (x0+x1)*0.5
    avg = tl.fma(x0, 0.5, tl.fma(x1, 0.5, 0.0))
    tl.store(p_ptr + p, avg)


@triton.jit
def _gelu_kernel(p_ptr, o_ptr):
    # Exact nn.GELU() ('none'): 0.5*x*(1+erf(x/sqrt(2))). Scalar per element.
    q = tl.program_id(0)
    a = tl.load(p_ptr + q)
    e = tl.erf(a * 0.70710678118654752440)
    r = 0.5 * a * (1.0 + e)
    tl.store(o_ptr + q, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        Lp = (L - 2) // 2 + 1
        x = x.contiguous()
        dev = x.device
        M = N * C * Lp
        pool = torch.empty((N, C, Lp), device=dev, dtype=x.dtype)
        out = torch.empty((N, C, Lp), device=dev, dtype=x.dtype)

        _pool1d_kernel[(M,)](x, pool, C, L, Lp)
        _gelu_kernel[(M,)](pool, out)
        return out
