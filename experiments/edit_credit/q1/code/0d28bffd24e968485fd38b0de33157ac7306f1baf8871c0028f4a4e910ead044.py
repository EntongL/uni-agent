import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_leaky_fwd_kernel(
    Xp,
    Yp,
    Wp,
    Bp,
    RMP,
    RVP,
    N,
    eps,
    alpha,
    momentum,
    TILE: tl.constexpr,
):
    c = tl.program_id(0)
    offs = tl.arange(0, TILE)
    mask = offs < N
    base = Xp + c * N
    xv = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    nf = N.to(tl.float32)
    s = tl.sum(xv)
    mean = s / nf
    xc = tl.where(mask, xv - mean, 0.0)
    biascorr = (nf / (nf - 1.0))
    E2 = tl.sum(xc * xc) / nf
    unbiased_var = biascorr * E2
    inv_std = 1.0 / tl.sqrt(unbiased_var + eps)
    w = tl.load(Wp + c).to(tl.float32)
    b = tl.load(Bp + c).to(tl.float32)
    yd = (xc * inv_std) * w + b
    yd = tl.where(yd < 0.0, alpha * yd, yd)
    tl.store(Yp + c * N + offs, yd.to(Yp.dtype.element_ty), mask=mask)
    rm = tl.load(RMP + c).to(tl.float32)
    rv = tl.load(RVP + c).to(tl.float32)
    nf1 = nf - 1.0
    corr = nf1 * nf1 / (nf * (nf - 2.0))
    m2 = tl.sum(xc * xc)
    running_var = (m2 * biascorr - (nf1 / nf) * s * s) * corr
    nr = rm + momentum * (mean - rm)
    nv = rv + momentum * (running_var - rv)
    tl.store(RMP + c, nr.to(RMP.dtype.element_ty))
    tl.store(RVP + c, nv.to(RVP.dtype.element_ty))


def _bn2d_leaky(x, bn, lr):
    Nf = bn.num_features
    eps = bn.eps
    momentum = bn.momentum
    alpha = lr.negative_slope
    weight = bn.weight
    bias = bn.bias
    running_mean = bn.running_mean
    running_var = bn.running_var
    if weight is None:
        weight = torch.ones_like(running_mean)
    if bias is None:
        bias = torch.zeros_like(running_mean)

    dims = x.dim()
    spatial_prod = 1
    for d in range(2, dims):
        spatial_prod *= x.shape[d]
    N = x.shape[0] * spatial_prod
    C = Nf

    x_c = x.reshape(-1, C, spatial_prod).permute(1, 0, 2).reshape(C, N)
    x_c = x_c.contiguous()
    if x_c.dtype != torch.float32:
        x_c = x_c.float()

    TILE = triton.next_power_of_2(max(N, 1))
    y_c = torch.empty_like(x_c)
    _bn_leaky_fwd_kernel[(C,)](
        x_c, y_c, weight, bias, running_mean, running_var,
        N, eps, alpha, momentum, TILE,
    )
    y = y_c.reshape(C, N // spatial_prod, spatial_prod).permute(1, 0, 2).reshape(
        x.shape[0], C, *x.shape[2:]
    )
    return y.to(x.dtype)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)

    def forward(self, x):
        return _bn2d_leaky(x, self.batchnorm, self.leakyrelu)
