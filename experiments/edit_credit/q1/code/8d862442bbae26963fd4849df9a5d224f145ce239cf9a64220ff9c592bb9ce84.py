import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_copy_kernel(x_ptr, xr_ptr, nDHW, C, D, H, W, s,
                      BLOCK: tl.constexpr):
    # xr[n,d,h,w,c] = x[n,d,h,w,c] with dims (0,1,2) rolled by s.
    # elementwise in (N,D,H,W); C is contiguous -> copy whole c-slice once.
    n = tl.program_id(0)
    d = tl.program_id(1)
    h = tl.program_id(2)
    N = tl.num_programs(0)
    D_ = tl.num_programs(1)
    H_ = tl.num_programs(2)
    base_in = n * nDHW + (d * H_ + h) * W
    dn = (n - s) % N
    dd = (d - s) % D_
    dh = (h - s) % H_
    base_out = dn * nDHW + (dd * H_ + dh) * W
    for start in tl.range(0, C, BLOCK):
        cc = start + tl.arange(0, BLOCK)
        w = tl.arange(0, BLOCK)
        inoff = base_in + w[:, None] * C + cc[None, :]
        outoff = base_out + w[:, None] * C + cc[None, :]
        val = tl.load(x_ptr + inoff)
        tl.store(xr_ptr + outoff, val)


@triton.jit
def _bn_stats_kernel(xr_ptr, mu_ptr, var_ptr, N, D, H, W, sCDHW,
                     eps, num_batches_ptr, BLOCK: tl.constexpr):
    # canonical affine-in-r full-range scan over contiguous per-channel slice.
    c = tl.program_id(0)
    sNHW = N * D * H * W
    m = tl.zeros((BLOCK,), dtype=tl.float32)
    m2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, sNHW, BLOCK):
        r = start + tl.arange(0, BLOCK)
        idx = c * sCDHW + r
        v = tl.load(xr_ptr + idx).to(tl.float32)
        m += v
        m2 += v * v
    mean = tl.sum(m) / sNHW
    var = tl.sum(m2) / (sNHW - 1) - mean * mean
    tl.store(mu_ptr + c, mean)
    tl.store(var_ptr + c, var)
    tl.store(num_batches_ptr, tl.load(num_batches_ptr) + 1)


@triton.jit
def _bn_apply_kernel(xr_ptr, mu_ptr, var_ptr, w_ptr, b_ptr, out_ptr,
                     N, D, H, W, sCDHW, eps, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    sNHW = N * D * H * W
    mu = tl.load(mu_ptr + c)
    va = tl.load(var_ptr + c)
    wt = tl.load(w_ptr + c)
    bb = tl.load(b_ptr + c)
    std = tl.sqrt(va + eps)
    inv = wt / std
    off = c * sCDHW
    for start in range(0, sNHW, BLOCK):
        r = start + tl.arange(0, BLOCK)
        v = tl.load(xr_ptr + off + r).to(tl.float32)
        y = (v - mu) * inv + bb
        tl.store(out_ptr + off + r, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        bn = self.batchnorm
        N, C, D, H, W = x.shape
        s = self.roll_amount
        dev = x.device
        eps = bn.eps
        training = bn.training

        # contiguous per-channel slice size
        sCDHW = D * H * W          # per-c stride of contiguous channel slice
        nDHW = D * H * W * C       # contiguous elements of one (n,d,h) slab
        BLOCK_R = 1024
        BLOCK_C = 64

        # Phase 1: roll over dims (0,1,2) -> xr
        xr = torch.empty_like(x)
        _roll_copy_kernel[(N, D, H)](
            x, xr, nDHW, C, D, H, W, s,
            BLOCK=BLOCK_C, num_warps=4)

        wt = bn.weight
        bs = bn.bias
        out = torch.empty_like(x)

        if training:
            mu = torch.empty(C, device=dev, dtype=torch.float32)
            var = torch.empty(C, device=dev, dtype=torch.float32)
            nb = torch.zeros(1, device=dev, dtype=torch.int64)
            _bn_stats_kernel[(C,)](
                xr, mu, var, N, D, H, W, sCDHW, eps, nb,
                BLOCK=BLOCK_R, num_warps=8)
            bn.running_mean.copy_(mu)
            bn.running_var.copy_(var)
            bn.num_batches_tracked += 1
            _bn_apply_kernel[(C,)](
                xr, mu, var, wt, bs, out,
                N, D, H, W, sCDHW, eps, BLOCK=BLOCK_R, num_warps=8)
        else:
            rm = bn.running_mean
            rv = bn.running_var
            _bn_apply_kernel[(C,)](
                xr, rm, rv, wt, bs, out,
                N, D, H, W, sCDHW, eps, BLOCK=BLOCK_R, num_warps=8)
        return out
