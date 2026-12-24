import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr,
    stats_ptr,
    B, C, H, W, D,
    s0, s1, s2,
    T: tl.constexpr,
    BLOCK_NC: tl.constexpr,
):
    # fp32 only. Grid (C, T). For fixed (c, tile) accumulate per-column fp32
    # sums over all n in NCHW of the torched-roll source element (index via
    # modular arithmetic); the per-column fp32 vector reduction + cross-tile
    # combine gives a stable fp32 sum/sumsq per feature.
    c = tl.program_id(0)
    tile = tl.program_id(1)
    base = c * (H * W * D)
    n = tl.arange(0, BLOCK_NC)
    mask = n < D
    acc_sum = tl.zeros((BLOCK_NC,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK_NC,), dtype=tl.float32)
    for i in range(0, B):
        b = (i + s0) % B
        for j in range(0, H):
            hh = (j + s1) % H
            for k in range(0, W):
                ww = (k + s2) % W
                for m in range(0, D):
                    dd = (m + s2) % D
                    idx = b * (C * H * W * D) + base + hh * (W * D) + ww * D + dd
                    v = tl.load(x_ptr + idx + n, mask=mask, other=0.0)
                    acc_sum += v
                    acc_sq += v * v
    colsum = tl.sum(acc_sum, axis=0)
    colsq = tl.sum(acc_sq, axis=0)
    tl.store(stats_ptr + tile * (C * BLOCK_NC) + c * BLOCK_NC + n, colsum, mask=mask)
    tl.store(stats_ptr + T * (C * BLOCK_NC) + tile * (C * BLOCK_NC) + c * BLOCK_NC + n, colsq, mask=mask)


@triton.jit
def _bn_affine_kernel(
    stats_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    C,
    T,
    inv_nhw,
    eps,
    BLOCK_NC: tl.constexpr,
):
    # fp32 only. Grid (C,). Combine T tiles, compute per-feature affine.
    c = tl.program_id(0)
    n = tl.arange(0, BLOCK_NC)
    mask = n < 32
    acc_s = tl.zeros((BLOCK_NC,), dtype=tl.float32)
    acc_q = tl.zeros((BLOCK_NC,), dtype=tl.float32)
    for t in range(0, T):
        colsum = tl.load(stats_ptr + t * (C * BLOCK_NC) + c * BLOCK_NC + n, mask=mask, other=0.0)
        colsq = tl.load(stats_ptr + T * (C * BLOCK_NC) + t * (C * BLOCK_NC) + c * BLOCK_NC + n, mask=mask, other=0.0)
        acc_s += colsum
        acc_q += colsq
    s = tl.sum(acc_s, axis=0)
    q = tl.sum(acc_q, axis=0)
    mean = s * inv_nhw
    var = q * inv_nhw - mean * mean
    var = tl.where(var < 0.0, 0.0, var)
    inv = tl.rsqrt(var + eps)
    g = tl.load(gamma_ptr + c)
    beta = tl.load(beta_ptr + c)
    a = g * inv
    bb = beta - mean * a
    tl.store(out_ptr + c, a)
    tl.store(out_ptr + C + c, bb)


@triton.jit
def _bn_normalize_kernel(
    x_ptr,
    out_ptr,
    outc_ptr,
    B, C, H, W, D,
    s0, s1, s2,
    BLOCK_N: tl.constexpr,
):
    # Grid (B, C). For fixed (b,c) compute roll-shifted (hh,ww) and normalize
    # the flattened depth plane with the precomputed fp32 affine (a, bb).
    b = tl.program_id(0)
    c = tl.program_id(1)
    a = tl.load(outc_ptr + c)
    bb = tl.load(outc_ptr + C + c)
    hh = (b + s1) % H
    out_plane = b * (C * H * W * D) + c * (H * W * D) + hh * (W * D)
    idx = tl.arange(0, BLOCK_N)
    for ww in range(0, W):
        wsrc = (ww + s2) % W
        out_base = ww * D
        for dd in range(0, D):
            dsrc = (dd + s2) % D
            offs = wsrc * D + dsrc + idx
            v = tl.load(x_ptr + offs)
            tl.store(out_ptr + out_plane + out_base + dd + idx, a * v + bb)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self._bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        B, C, H, W, D = x.shape
        x = x.contiguous()
        s = self.roll_amount

        w = self._bn.weight
        bpar = self._bn.bias
        if w is None:
            w = torch.ones(C, device=x.device, dtype=x.dtype)
        if bpar is None:
            bpar = torch.zeros(C, device=x.device, dtype=x.dtype)

        out = torch.empty_like(x)
        T = 4
        BNCD = 32
        stats = torch.empty(2 * T * C * BNCD, device=x.device, dtype=x.dtype)
        outc = torch.empty(2 * C, device=x.device, dtype=x.dtype)

        _bn_stats_kernel[(C, T)](
            x, stats, B, C, H, W, D, s, s, s, T=T, BLOCK_NC=BNCD,
        )
        _bn_affine_kernel[(C,)](
            stats, w, bpar, outc, C, T, 1.0 / (H * W * D), self._bn.eps, BLOCK_NC=BNCD,
        )
        _bn_normalize_kernel[(B, C)](
            x, out, outc, B, C, H, W, D, s, s, s, BLOCK_N=D,
        )
        return out
