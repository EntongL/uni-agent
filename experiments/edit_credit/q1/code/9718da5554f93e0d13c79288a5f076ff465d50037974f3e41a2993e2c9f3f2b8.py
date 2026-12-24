import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn3d_stats_kernel(x, sm, sq,
                       N, C, D, H, W,
                       SHW, BLK):
    # grid (C, N): one program per (channel, n-slice); reduces over (d,h,w)
    c = tl.program_id(0)
    n = tl.program_id(1)
    offs = tl.arange(0, BLK)
    mask = offs < SHW
    base = (n * C + c) * SHW
    xv = tl.load(x + base + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sum(xv)
    q = tl.sum(xv * xv)
    tl.store(sm + c * N + n, s)
    tl.store(sq + c * N + n, q)


@triton.jit
def _bn3d_reduce_kernel(sm, sq, mean, var,
                        N, C, BLK):
    # grid (C,): fold the N-slice dim
    c = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < N
    s = tl.load(sm + c * N + offs, mask=mask, other=0.0)
    q = tl.load(sq + c * N + offs, mask=mask, other=0.0)
    Nf = N.to(tl.float32)
    tot_s = tl.sum(s)
    tot_q = tl.sum(q)
    m = tot_s / Nf
    v = tot_q / Nf - m * m
    tl.store(mean + c, m)
    tl.store(var + c, v)


@triton.jit
def _bn3d_apply_kernel(x, weight, bias, mean, var, rm, rv,
                       out, C, D, H, W, M, eps, mom,
                       BLK):
    c = tl.program_id(0)
    d0 = tl.arange(0, BLK)
    dmask = d0 < D
    h0 = tl.arange(0, H)
    w0 = tl.arange(0, W)
    mean_c = tl.load(mean + c)
    var_c = tl.load(var + c)
    varf = var_c + eps
    rstd = 1.0 / tl.sqrt(varf)
    g = tl.load(weight + c).to(tl.float32)
    beta = tl.load(bias + c).to(tl.float32)
    # read input x[c, d, h, w] via rolled source coords
    ds = ((d0 - M) % D)[:, None, None]
    hs = ((h0 - M) % H)[None, :, None]
    ws = ((w0 - M) % W)[None, None, :]
    sidx = ds * H * W + hs * W + ws
    xval = tl.load(x + c * D * H * W + sidx, mask=dmask[:, None, None], other=0.0).to(tl.float32)
    y = (xval - mean_c) * rstd * g + beta
    # write to rolled output position (inverse of source roll)
    dd = ((d0 + M) % D)[:, None, None]
    hd = ((h0 + M) % H)[None, :, None]
    wd = ((w0 + M) % W)[None, None, :]
    didx = dd * H * W + hd * W + wd
    tl.store(out + c * D * H * W + didx, y.to(out.dtype.element_ty), mask=dmask[:, None, None])
    # update running stats (in-place, matching torch BN3d training)
    rmv = tl.load(rm + c)
    rvv = tl.load(rv + c)
    tl.store(rm + c, (1.0 - mom) * rmv + mom * mean_c)
    tl.store(rv + c, (1.0 - mom) * rvv + mom * var_c)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        device = x.device
        N, C, D, H, W = x.shape
        bn = self.bn
        eps = float(bn.eps)
        mom = float(bn.momentum)
        M = self.roll_amount

        if not self.training:
            x = torch.roll(x, shifts=(M, M, M), dims=(0, 1, 2))
            return bn(x)

        out = torch.empty_like(x)
        weight = bn.weight
        bias = bn.bias
        rm = bn.running_mean
        rv = bn.running_var

        sm = torch.empty(C * N, device=device, dtype=torch.float32)
        sq = torch.empty(C * N, device=device, dtype=torch.float32)
        mean = torch.empty(C, device=device, dtype=torch.float32)
        var = torch.empty(C, device=device, dtype=torch.float32)

        SHW = D * H * W
        BLK_S = triton.next_power_of_2(SHW)
        BLK_D = triton.next_power_of_2(D)

        _bn3d_stats_kernel[(C, N)](
            x, sm, sq,
            N, C, D, H, W, SHW, BLK_S,
        )
        _bn3d_reduce_kernel[(C,)](
            sm, sq, mean, var,
            N, C, BLK_S,
        )
        _bn3d_apply_kernel[(C,)](
            x, weight, bias, mean, var, rm, rv,
            out, C, D, H, W, M, eps, mom,
            BLK_D,
        )
        return out
