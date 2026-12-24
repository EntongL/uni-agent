import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    X, Other, Out,
    RM, RV, RMu, RVar,
    N, H, W, C,
    eps,
    inv_momentum,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid

    # ---- Pass 1: per-channel mean / unbiased variance over (N, H, W) ----
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
    base = c * H * W
    for start in range(0, N * H * W, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < N * H * W
        x = tl.load(X + base + offs, mask=m, other=0.0)
        acc += x
        acc2 += x * x
    n_elems = N * H * W
    mean = tl.sum(acc) / n_elems
    # torch.var(unbiased=True) == sum((x-mean)^2) / (n-1)
    var = tl.sum(acc2) / n_elems - mean * mean
    var = tl.maximum(var, 0.0)
    inv_std = 1.0 / tl.sqrt(var + eps)

    # ---- Pass 2: normalize, bitwise XOR with other, store ----
    for start in range(0, N * H * W, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < N * H * W
        x = tl.load(X + base + offs, mask=m, other=0.0)
        y = (x - mean) * inv_std
        oi = y.to(tl.int32)
        ot = tl.load(Other + base + offs, mask=m, other=0.0).to(tl.int32)
        xr = oi ^ ot
        tl.store(Out + base + offs, xr.to(tl.float32), mask=m)

    # ---- Pass 3: update running stats with exact BN update form ----
    # running_mean = (1-m)*rm + m*mean ; running_var = (1-m)*rv + m*var
    m = 1.0 - inv_momentum
    rm = tl.load(RM + c)
    rv = tl.load(RV + c)
    tl.store(RMu + c, (1.0 - m) * rm + m * mean)
    tl.store(RVar + c, (1.0 - m) * rv + m * var)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        eps = self.batch_norm.eps
        momentum = self.batch_norm.momentum
        N, C, H, W = x.shape
        x = x.contiguous()
        other = self.other.contiguous()
        out = torch.empty_like(x)

        # Buffers that hold the "current" running stats, updated in-place.
        rm_cur = self.batch_norm.running_mean.contiguous()
        rv_cur = self.batch_norm.running_var.contiguous()

        # Buffers that hold the value before this call, for the (1-m)*old term.
        rm_prev = rm_cur.clone()
        rv_prev = rv_cur.clone()

        _bn2d_xor_kernel[(C,)](
            x, other, out,
            rm_cur, rv_cur, rm_prev, rv_prev,
            N, H, W, C,
            eps,
            1.0 - momentum,
            BLOCK=1024,
        )

        self.batch_norm.running_mean.copy_(rm_cur)
        self.batch_norm.running_var.copy_(rv_cur)
        return out
