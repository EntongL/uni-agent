import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bnprod_fused(
    X,
    Y,
    weight,
    bias,
    P,
    R,
    B,
    H,
    W,
    n,
    nf,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    affine: tl.constexpr,
    eps: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)

    off = tl.arange(0, BLOCK)
    mask = off < B

    # ---- per-c stats over the [B,H,W] slice (contiguous in memory) ----
    base = pid_c * n
    s = tl.zeros([BLOCK], tl.float32)
    ss = tl.zeros([BLOCK], tl.float32)
    for o in range(0, n, BLOCK):
        x = tl.load(X + base + o + off, mask=mask, other=0.0).to(tl.float32)
        s += x
        ss += x * x
    mean = tl.sum(tl.sum(s, 1)) / nf
    var = tl.sum(tl.sum(ss, 1)) / nf - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- per-row normalization y, accumulate partial cross-c product ----
    pacc = tl.zeros([BLOCK], tl.float32)
    for o in range(0, n, BLOCK):
        idx = base + o + off
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        if affine:
            w = tl.load(weight + pid_c)
            b = tl.load(bias + pid_c)
            y = (x - mean) * rstd * w + b
        else:
            y = (x - mean) * rstd
        tl.store(Y + idx, y, mask=mask)
        pacc += tl.log(y)

    # cross-program combine: each program contributes its [BLOCK] partial to its rows
    for k in range(0, C):
        basek = k * B * BLOCK
        tl.atomic_add(P + basek + pid_r * BLOCK + off, pacc)
    rsum = tl.load(P + pid_c * B * BLOCK + pid_r * BLOCK + off, mask=mask, other=0.0)
    tl.store(R + pid_r * BLOCK + off, tl.exp(rsum), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.zeros(1, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, B, H, W = x.shape
        n = B * H * W
        device = x.device

        out = torch.empty(B * H * W, device=device, dtype=x.dtype)
        P = torch.zeros(C * B * H * W, device=device, dtype=torch.float32)
        R = torch.empty(B * H * W, device=device, dtype=torch.float32)

        BLOCK = 1024
        if n % BLOCK != 0:
            BLOCK = 512 if n % 512 == 0 else 256

        _bnprod_fused[(C, B * H * W // BLOCK)](
            x, out, self.weight, self.bias, P, R,
            B, H, W, n, float(n),
            C=C, BLOCK=BLOCK,
            affine=self.affine,
            eps=self.eps,
            num_warps=8,
        )

        self.num_batches_tracked += 1
        return out
