import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    X,
    M,
    V,
    RM,
    RV,
    running_mean,
    running_var,
    H: tl.constexpr,
    W: tl.constexpr,
    momentum: tl.constexpr,
    eps: tl.constexpr,
    track: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    c = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    base = c * H * W

    s = 0.0
    ss = 0.0
    for h0 in tl.range(0, H, BLOCK_H):
        for w0 in tl.range(0, W, BLOCK_W):
            idx = base + (h0 + offs_h)[:, None] * W + (w0 + offs_w)[None, :]
            x = tl.load(X + idx).to(tl.float32)
            s += tl.sum(x)
            ss += tl.sum(x * x)

    n = (H * W).to(tl.float32)
    mean = s / n
    var = ss / n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var + eps)
    rstd = 1.0 / std

    tl.store(M + c, mean)
    tl.store(V + c, rstd)

    if track:
        rmean = tl.load(running_mean + c).to(tl.float32)
        rvar = tl.load(running_var + c).to(tl.float32)
        nmean = (1.0 - momentum) * rmean + momentum * mean
        nvar = (1.0 - momentum) * rvar + momentum * var
        tl.store(running_mean + c, nmean)
        tl.store(running_var + c, nvar)


@triton.jit
def _bn_prod_kernel(
    X,
    M,
    V,
    Y,
    weight,
    bias,
    H: tl.constexpr,
    W: tl.constexpr,
    N: tl.constexpr,
    affine: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    c = tl.program_id(0)
    mean = tl.load(M + c)
    rstd = tl.load(V + c)
    if affine:
        w = tl.load(weight + c)
        b = tl.load(bias + c)
    else:
        w = 1.0
        b = 0.0

    base = c * H * W
    prod = 1.0
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    for h0 in tl.range(0, H, BLOCK_H):
        for w0 in tl.range(0, W, BLOCK_W):
            idx = base + (h0 + offs_h)[:, None] * W + (w0 + offs_w)[None, :]
            x = tl.load(X + idx).to(tl.float32)
            y = (x - mean) * rstd * w + b
            tl.store(Y + idx, y)
            prod = prod * tl.prod(y, 0)
            prod = prod * tl.prod(prod, 1)

    tl.store(Y + c * N, prod)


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
        B, C, H, W = x.shape
        N = H * W
        device = x.device

        mean = torch.empty(C, device=device, dtype=torch.float32)
        rstd = torch.empty(C, device=device, dtype=torch.float32)
        y = torch.empty_like(x)

        _bn_stats_kernel[(C,)](
            x, mean, rstd, mean, rstd,
            self.running_mean, self.running_var,
            H, W,
            momentum=self.momentum,
            eps=self.eps,
            track=self.track_running_stats,
            BLOCK_H=32,
            BLOCK_W=32,
            num_warps=4,
        )

        _bn_prod_kernel[(C,)](
            x, mean, rstd, y, self.weight, self.bias,
            H, W, C * N,
            affine=self.affine,
            BLOCK_H=32,
            BLOCK_W=32,
            num_warps=4,
        )

        self.num_batches_tracked += 1
        return y
