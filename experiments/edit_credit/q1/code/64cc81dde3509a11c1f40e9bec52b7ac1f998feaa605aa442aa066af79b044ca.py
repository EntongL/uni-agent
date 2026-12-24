import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_pass1(X, M, V, H, W,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)

    x_base = X + pid_n * (H * W) + pid_c
    base = x_base * H * W

    s0 = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32)
    s1 = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32)
    for h in range(H):
        for w in range(W):
            offs = h * BLOCK_W + tl.arange(0, BLOCK_W)
            ptrs = base + offs * H * W + w
            val = tl.load(ptrs)
            s0 += val
            s1 += val * val

    mean = tl.sum(s0) / (H * W)
    var = tl.sum(s1) / (H * W) - mean * mean

    tl.store(M + pid_n * tl.num_programs(0) + pid_c, mean)
    tl.store(V + pid_n * tl.num_programs(0) + pid_c, var)


@triton.jit
def _groupnorm_pass2(X, Y, M, V, Wt, B, H, W, eps,
                     AFFINE: tl.constexpr,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)

    x_base = X + pid_n * (H * W) + pid_c
    base = x_base * H * W

    mean = tl.load(M + pid_n * tl.num_programs(0) + pid_c)
    var = tl.load(V + pid_n * tl.num_programs(0) + pid_c)
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        wt = tl.load(Wt + pid_c)
        b = tl.load(B + pid_c)
    else:
        wt = 1.0
        b = 0.0

    for h in range(H):
        for w in range(W):
            offs = h * BLOCK_W + tl.arange(0, BLOCK_W)
            ptrs = base + offs * H * W + w
            val = tl.load(ptrs)
            normed = (val - mean) * rstd
            res = normed * wt + b
            tl.store(ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 4:
            N, C, H, W = shape
        else:
            N, C, H, W = shape[0], shape[1], 1, shape[2]
        M = torch.empty((N, C), device=x.device, dtype=torch.float32)
        V = torch.empty((N, C), device=x.device, dtype=torch.float32)
        out = torch.empty_like(x)

        grid = (C, N)
        _groupnorm_pass1[(grid,)](x, M, V, H, W, BLOCK_H=8, BLOCK_W=8)
        _groupnorm_pass2[(grid,)](x, out, M, V, self.weight, self.bias,
                                  H, W, self.eps, AFFINE=self.affine,
                                  BLOCK_H=8, BLOCK_W=8)
        return out
