import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn3d_stats_kernel(x, sm, sq, N, C, SHW, NS, BLK: tl.constexpr):
    # grid (C, NS): one program reduces one (channel, n-slice) over (d,h,w),
    # possibly looping over several BLK sub-tiles (NS == cdiv(SHW, BLK)).
    c = tl.program_id(0)
    n = tl.program_id(1)
    s = tl.zeros((), dtype=tl.float32)
    q = tl.zeros((), dtype=tl.float32)
    base = (n * C + c) * SHW
    for k in tl.static_range(NS):
        offs = k * BLK + tl.arange(0, BLK)
        mask = offs < SHW
        xv = tl.load(x + base + offs, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(xv)
        q += tl.sum(xv * xv)
    tl.store(sm + c * N + n, s)
    tl.store(sq + c * N + n, q)


@triton.jit
def _bn3d_reduce_kernel(sm, sq, mean, var, N, C, BLK: tl.constexpr):
    # grid (C,): fold the N-slice dim (N == BLK power of two)
    c = tl.program_id(0)
    offs = tl.arange(0, BLK)
    s = tl.load(sm + c * N + offs)
    q = tl.load(sq + c * N + offs)
    Nf = N.to(tl.float32)
    tot_s = tl.sum(s)
    tot_q = tl.sum(q)
    m = tot_s / Nf
    v = tot_q / Nf - m * m
    tl.store(mean + c, m)
    tl.store(var + c, v)


@triton.jit
def _bn3d_apply_kernel(x, weight, bias, mean, var, rm, rv, out,
                       C, D, H, W, M, eps, mom, BLK: tl.constexpr):
    # grid (C,): program handles one channel's (d,h,w) block as a flat vector.
    c = tl.program_id(0)
    off = tl.arange(0, BLK)
    # decompose flat index within the channel block: idx = d*HW + hh, hh = h*W + w
    HW = H * W
    d0 = off // HW
    r = off - d0 * HW
    h0 = r // W
    w0 = r - h0 * W
    mean_c = tl.load(mean + c)
    var_c = tl.load(var + c)
    varf = var_c + eps
    rstd = 1.0 / tl.sqrt(varf)
    g = tl.load(weight + c).to(tl.float32)
    beta = tl.load(bias + c).to(tl.float32)
    ds = ((d0 - M) % D) * HW + ((h0 - M) % H) * W + ((w0 - M) % W)
    xval = tl.load(x + c * D * H * W + ds).to(tl.float32)
    y = (xval - mean_c) * rstd * g + beta
    dd = ((d0 + M) % D) * HW + ((h0 + M) % H) * W + ((w0 + M) % W)
    tl.store(out + c * D * H * W + dd, y.to(out.dtype.element_ty))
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
        BLK_S = 4096
        NS = triton.cdiv(SHW, BLK_S)
        BLK_N = triton.next_power_of_2(N)
        BLK_A = triton.next_power_of_2(SHW)

        _bn3d_stats_kernel[(C, N)](
            x, sm, sq, N, C, SHW, NS, BLK_S,
        )
        _bn3d_reduce_kernel[(C,)](
            sm, sq, mean, var, N, C, BLK_N,
        )
        _bn3d_apply_kernel[(C,)](
            x, weight, bias, mean, var, rm, rv, out,
            C, D, H, W, M, eps, mom, BLK_A,
        )
        return out
