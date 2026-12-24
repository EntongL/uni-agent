import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_leaky_fwd_kernel(
    Xp, Yp, Wp, Bp, RMP, RVP,
    N, eps, alpha, momentum,
    TILE: tl.constexpr,
):
    c = tl.program_id(0)
    offs = tl.arange(0, TILE)
    w = tl.load(Wp + c).to(tl.float32)
    b = tl.load(Bp + c).to(tl.float32)
    nf = N.to(tl.float32)

    s1 = tl.zeros([TILE], tl.float32)
    s2 = tl.zeros([TILE], tl.float32)
    for s in range(0, N, TILE):
        o = s + offs
        m = o < N
        xv = tl.load(Xp + c * N + o, mask=m, other=0.0).to(tl.float32)
        s1 += tl.where(m, xv, 0.0)
        s2 += tl.where(m, xv * xv, 0.0)

    mean = tl.sum(s1) / nf
    e2 = tl.sum(s2) / nf - mean * mean
    inv_std = 1.0 / tl.sqrt(e2 + eps)

    for s in range(0, N, TILE):
        o = s + offs
        m = o < N
        xv = tl.load(Xp + c * N + o, mask=m, other=0.0).to(tl.float32)
        yd = (xv - mean) * inv_std * w + b
        yd = tl.where(yd < 0.0, alpha * yd, yd)
        tl.store(Yp + c * N + o, yd, mask=m)

    rm = tl.load(RMP + c).to(tl.float32)
    rv = tl.load(RVP + c).to(tl.float32)
    nr = rm + momentum * (mean - rm)
    nv = rv + momentum * (e2 - rv)
    tl.store(RMP + c, nr.to(RMP.dtype.element_ty))
    tl.store(RVP + c, nv.to(RVP.dtype.element_ty))


def _bn2d_leaky(x, bn, lr):
    B, C, H, W = x.shape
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

    S = H * W
    N = B * S
    # contiguous NCHW -> [C][B][S] so that a channel's N samples are linearly contiguous
    xb = x.reshape(B, C, S)
    xb_t = xb.transpose(0, 1).reshape(C, N).contiguous()
    if xb_t.dtype != torch.float32:
        xb_t = xb_t.float()
    y_c = torch.empty_like(xb_t)
    TILE = 1024
    _bn_leaky_fwd_kernel[(C,)](
        xb_t, y_c, weight, bias, running_mean, running_var,
        N, eps, alpha, momentum, TILE,
    )
    y = y_c.reshape(C, B, S).transpose(0, 1).reshape(B, C, H, W)
    return y.to(x.dtype)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)

    def forward(self, x):
        return _bn2d_leaky(x, self.batchnorm, self.leakyrelu)
