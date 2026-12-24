import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rollbn_fused_kernel(
    X, Y,
    G, B_, RMEAN, RVAR,
    B, C, W, H, D,
    shift, eps, momentum,
    NCH, NCHD,
    BLOCK: tl.constexpr,
):
    """Single fused kernel: per-channel mean/var reduction over the (b,w,h,d)
    domain of torch.roll, then affine batchnorm writeback.  No atomic_add, no
    second kernel, no python min().  Fixed grid of B*C programs (<=65535)."""
    pid = tl.program_id(0)
    c = pid % C
    b = pid // C

    # --- per (c,b) source-domain coordinate ranges after the roll ---
    dlo = tl.maximum(b - shift, 0)
    dhi = tl.minimum(B - 1 - shift, B - 1)
    wlo = tl.maximum(c - shift, 0)
    whi = tl.minimum(W - 1 - shift, W - 1)
    hlo = tl.maximum(c - shift, 0)
    hhi = tl.minimum(H - 1 - shift, H - 1)

    # --- phase 1: sum(x) and sum(x^2) over the (b,w,h,d) domain of channel c ---
    acc_s = tl.zeros((BLOCK,), tl.float32)
    acc_sq = tl.zeros((BLOCK,), tl.float32)
    dvec = tl.arange(0, BLOCK)
    for dbase in range(dlo, dhi + 1):
        for wbase in range(wlo, whi + 1):
            for hbase in range(hlo, hhi + 1):
                off = ((dbase * C + c) * W + wbase) * (H * D) + hbase * D + dvec
                xv = tl.load(X + off).to(tl.float32)
                acc_s += xv
                acc_sq += xv * xv
    s = tl.sum(acc_s)
    sq = tl.sum(acc_sq)

    n = NCH.to(tl.float32)
    mu = s / n
    var = tl.maximum(sq / n - mu * mu, 1e-12)
    invstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + c).to(tl.float32)
    bt = tl.load(B_ + c).to(tl.float32)
    a = g * invstd
    bb = bt - mu * invstd

    # --- phase 2: writeback y[b,c,w,h,d] over the full channel slab ---
    base = (b * C + c) * NCHD
    offs = tl.arange(0, BLOCK)
    for j in range(0, NCHD, BLOCK):
        off = base + j + offs
        x2 = tl.load(X + off).to(tl.float32)
        tl.store(Y + off, x2 * a + bb)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.num_features = num_features
        self.roll_amount = shift_amount
        self.gamma = nn.Parameter(torch.ones(num_features, dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer("running_mean", torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(num_features, dtype=torch.float32))
        self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.int64))
        self.affine = True
        self.track_running_stats = True
        self.eps = 1e-5
        self.momentum = 0.1

    def forward(self, x):
        dev = x.device
        shift = self.roll_amount
        eps = self.eps
        momentum = self.momentum

        B, C, W, H, D = x.shape
        x32 = x.contiguous().to(torch.float32)
        y = torch.empty_like(x32)

        gamma = self.gamma.to(dev, torch.float32)
        beta = self.beta.to(dev, torch.float32)
        rm = self.running_mean.to(dev, torch.float32)
        rv = self.running_var.to(dev, torch.float32)

        # global running-stat update values (exact batch stats of the rolled input)
        xg = x32.reshape(-1)
        gmean = torch.mean(xg)
        gvar = torch.var(xg, unbiased=False)
        rm_new = (1.0 - momentum) * gmean + momentum * rm
        rv_new = (1.0 - momentum) * gvar + momentum * rv

        NCH = W * H * D
        NCHD = W * H * D * D
        BLOCK = 32

        _rollbn_fused_kernel[(B * C,)](
            x32, y, gamma, beta, rm, rv,
            B, C, W, H, D,
            shift, eps, momentum,
            NCH, NCHD,
            BLOCK=BLOCK,
        )

        self.running_mean.copy_(rm_new)
        self.running_var.copy_(rv_new)
        self.num_batches_tracked += 1
        return y
