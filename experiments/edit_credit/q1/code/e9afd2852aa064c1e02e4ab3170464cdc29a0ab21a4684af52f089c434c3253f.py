import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linround_f64_kernel(Xp, Wp, Bp, Op, M, K, N):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    k_off = tl.arange(0, K)
    xb = tl.load(Xp + pm * K + k_off)
    acc = tl.zeros((N,), dtype=tl.float64)
    for nn in tl.static_range(N):
        wv = tl.load(Wp + nn * K + k_off)
        acc += wv.to(tl.float64) * xb.to(tl.float64)[None, :]
    acc = tl.sum(acc, 1)
    bv = tl.load(Bp + pn)
    acc = acc + bv.to(tl.float64)[None, :]
    acci = acc.to(tl.int64)
    frac = acci.to(tl.float64) - acc
    eq = (frac == 0.5) & ((aci & 1) == 0)
    rt = tl.where(eq, acci, acci + 1)
    tl.store(Op + pm * N + pn, rt.to(Op.dtype.element_ty))


@triton.jit
def _linround_scalar_kernel(Xp, Wp, Bp, Op, M, K, N):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    acc = tl.zeros((1,), dtype=tl.float32)
    for nn in tl.static_range(N):
        for k in tl.static_range(K):
            xv = tl.load(Xp + pm * K + k)
            wv = tl.load(Wp + nn * K + k)
            acc += (wv * xv)[None, :]
    bv = tl.load(Bp + pn)
    acc = acc + bv[None, :]
    a32 = tl.sum(acc, 1).to(tl.int32)
    a64 = a32.to(tl.float64)
    frac64 = a64 - a32
    eq64 = (frac64 == 0.5) & ((a32 & 1) == 0)
    rt64 = tl.where(eq64, a64, a64 + 1.0)
    rt = rt64.to(tl.int32)
    tl.store(Op + pm * N + pn, rt.to(Op.dtype.element_ty))


def _run_linear_round(x, weight, bias, opdt):
    xf = x.contiguous()
    M, K = xf.shape
    N = weight.shape[0]
    xfp = xf.view(-1).to(torch.float32)
    wp = weight.view(-1).to(torch.float32)
    bp = bias.view(-1).to(torch.float32)
    out = torch.empty((M, N), dtype=opdt, device=xf.device)
    op = out.view(-1)
    if K <= 2048:
        _linround_f64_kernel[(M, N)](xfp, wp, bp, op, M, K, N)
    else:
        _linround_scalar_kernel[(M, N)](xfp, wp, bp, op, M, K, N)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return _run_linear_round(x, self.linear.weight, self.bias, x.dtype)


batch_size = 16
in_features = 8
out_features = 4
bias_shape = (out_features,)


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features, bias_shape]
