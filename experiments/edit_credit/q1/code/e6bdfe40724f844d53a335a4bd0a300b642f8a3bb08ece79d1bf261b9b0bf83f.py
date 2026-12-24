import torch
import torch.nn as nn
import triton
import triton.language as tl


# Kernel A: one program per (c, b, w, h).  Reads the rolled plane
# ((b,w,h) plane of channel c, each element rolled by -shift on its own
# spatial dim) as a contiguous [C,D] slice and atomically accumulates
# sum and sum-of-squares into the full per-channel totals SUM[c]/SQ[c].
# Inner block is one contiguous 32-lane vector; no nested runtime loops;
# no large tiles.
@triton.jit
def _plane_reduce_kernel(X, SUM, SQ, B, C, W, H, D, shift,
                         BLOCK_CD: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (W * H)
    w = (pid // H) % W
    h = pid % H
    c = pid % C

    bsrc = (b - shift) % B
    wsrc = (w - shift) % W
    hsrc = (h - shift) % H
    base = bsrc * (C * W * H * D) + c * (W * H * D) + wsrc * (H * D) + hsrc * D

    offs = tl.arange(0, BLOCK_CD)
    d = offs % D
    dsrc = (d - shift) % D
    addr = base + dsrc
    xv = tl.load(X + addr).to(tl.float32)
    s = tl.sum(xv)
    sq = tl.sum(xv * xv)
    tl.atomic_add(SUM + c, s)
    tl.atomic_add(SQ + c, sq)


# Kernel B: fixed grid of 256 programs over the flat rolled output tensor.
# Element e -> output index (b,c,w,h,d); source = same with each spatial dim
# rolled by -shift.  Per-channel stats come from SUM/SQ (channel totals).
# Elementwise; loops tiles via tl.num_programs(0).
@triton.jit
def _bn_apply_kernel(X, Y, SUM, SQ, GAMMA, BETA,
                     B, C, W, H, D, n_elem, eps, shift,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    n = (B * W * H * D).to(tl.float32)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    for _ in range(0, tl.cdiv(n_elem - pid * BLOCK, NPROG * BLOCK)):
        mask = offs < n_elem
        d = offs % D
        cdh = offs // D
        h = cdh % H
        cwh = cdh // H
        w = cwh % W
        bc = cwh // W
        c = bc % C
        b = bc // C
        dsrc = (d - shift) % D
        hsrc = (h - shift) % H
        wsrc = (w - shift) % W
        bsrc = (b - shift) % B
        src = bsrc * (C * W * H * D) + c * (W * H * D) + wsrc * (H * D) + hsrc * D + dsrc
        xv = tl.load(X + src, mask=mask, other=0.0).to(tl.float32)

        sc = tl.load(SUM + c, mask=mask, other=0.0)
        sqc = tl.load(SQ + c, mask=mask, other=0.0)
        mu = sc / n
        var = tl.maximum(sqc / n - mu * mu, 1e-12)
        invstd = 1.0 / tl.sqrt(var + eps)
        gam = tl.load(GAMMA + c, mask=mask, other=1.0).to(tl.float32)
        bet = tl.load(BETA + c, mask=mask, other=0.0).to(tl.float32)
        yv = xv * invstd * gam + (bet - mu * invstd)
        tl.store(Y + offs, yv, mask=mask)
        offs += NPROG * BLOCK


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

        # Exact batch stats of the rolled input (torch.roll is a permutation,
        # so these equal the stats of x).  Running-stat EMA, matching
        # torch.nn.BatchNorm3d in train mode.
        xg = x32.reshape(-1)
        gmean = torch.mean(xg)
        gvar = torch.var(xg, unbiased=False)
        rm_new = (1.0 - momentum) * gmean + momentum * rm
        rv_new = (1.0 - momentum) * gvar + momentum * rv

        SUM = torch.zeros(C, dtype=torch.float32, device=dev)
        SQ = torch.zeros(C, dtype=torch.float32, device=dev)

        BLOCK_CD = triton.next_power_of_2(C * D)
        _plane_reduce_kernel[(C * B * W * H,)](
            x32, SUM, SQ, B, C, W, H, D, shift, BLOCK_CD=BLOCK_CD,
        )

        n_elem = B * C * W * H * D
        BLOCK = 1024
        nprog = triton.cdiv(n_elem, BLOCK)
        _bn_apply_kernel[(nprog,)](
            x32, y, SUM, SQ, gamma, beta,
            B, C, W, H, D, n_elem, eps, shift, BLOCK=BLOCK,
        )

        self.running_mean.copy_(rm_new)
        self.running_var.copy_(rv_new)
        self.num_batches_tracked += 1
        return y
