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
    BLOCK_NC: tl.constexpr,
):
    # One program per feature channel c; accumulate sum / sumsq over all n in
    # NCHW of the torched-roll source element (index via modular arithmetic).
    c = tl.program_id(0)
    base = c * (H * W * D)
    n = tl.arange(0, BLOCK_NC)
    acc_sum = tl.zeros((BLOCK_NC,), dtype=tl.float64)
    acc_sq = tl.zeros((BLOCK_NC,), dtype=tl.float64)
    for i in range(0, B):
        b = (i + s0) % B
        for j in range(0, H):
            hh = (j + s1) % H
            for k in range(0, W):
                ww = (k + s2) % W
                for m in range(0, D):
                    dd = (m + s2) % D
                    idx = b * (C * H * W * D) + base + hh * (W * D) + ww * D + dd
                    v = tl.load(x_ptr + idx + n).to(tl.float64)
                    acc_sum += v
                    acc_sq += v * v
    tl.store(stats_ptr + c, tl.sum(acc_sum))
    tl.store(stats_ptr + C + c, tl.sum(acc_sq))


@triton.jit
def _bn_affine_kernel(
    stats_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    C,
    inv_nhw,
    eps,
):
    # Compute per-feature affine (a, bb). All scalar math done on a length-1
    # f64 tensor (no scalar f64 arithmetic ops) then stored in fp32; downstream
    # kernel consumes fp32, so fp32 rounding is the only error source.
    c = tl.program_id(0)
    s = tl.load(stats_ptr + c)
    q = tl.load(stats_ptr + C + c)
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
    # Grid (B, C). For fixed (b,c) the roll-shifted (hh,ww) and normalize the
    # flattened depth plane with the precomputed fp32 affine (a, bb).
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
        stats = torch.empty(2 * C, device=x.device, dtype=x.dtype)
        outc = torch.empty(2 * C, device=x.device, dtype=x.dtype)

        _bn_stats_kernel[(C,)](
            x, stats, B, C, H, W, D, s, s, s, BLOCK_NC=16,
        )
        _bn_affine_kernel[(C,)](
            stats, w, bpar, outc, C, 1.0 / (H * W * D), self._bn.eps,
        )
        _bn_normalize_kernel[(B, C)](
            x, out, outc, B, C, H, W, D, s, s, s, BLOCK_N=D,
        )
        return out
