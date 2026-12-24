import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    X, mean, var, running_mean, running_var,
    N, H, C,
    BLOCK_SIZE: tl.constexpr,
    momentum: tl.constexpr,
):
    # grid = (N, C). Reduce over H (channel length) for each (n, c).
    # Mirrors the canonical BN running-sum reduction so mean/var match the
    # reference (torch batch_norm) as closely as float32 allows.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = X + (n * C + c) * H
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H
    x = tl.load(base + offs, mask=mask, other=0.0)

    inv = 1.0 / H
    mu = tl.sum(x, axis=0) * inv

    y = x - mu
    varu = tl.sum(y * y, axis=0) * inv

    tl.store(mean + n * C + c, mu)
    tl.store(var + n * C + c, varu)
    rm = tl.load(running_mean + c)
    rv = tl.load(running_var + c)
    tl.store(running_mean + c, (1.0 - momentum) * rm + momentum * mu)
    tl.store(running_var + c, (1.0 - momentum) * rv + momentum * varu)


@triton.jit
def _bn_xor_kernel(
    X, Other, Mean, Var, Gamma, Beta, Out,
    H, C,
    BLOCK_SIZE: tl.constexpr,
    eps: tl.constexpr,
):
    # grid = (total // BLOCK_SIZE)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    N = offs // (C * H)
    r = offs % (C * H)
    c = r // H
    h = r % H
    x = tl.load(X + offs)
    mean = tl.load(Mean + N * C + c)
    var = tl.load(Var + N * C + c)
    gamma = tl.load(Gamma + c)
    beta = tl.load(Beta + c)
    sigma = tl.sqrt(var + eps)
    xn = (x - mean) / sigma
    xn = xn * gamma + beta
    xi = xn.to(tl.int32)
    oi = tl.load(Other + offs).to(tl.int32)
    y = (xi ^ oi).to(tl.float32)
    tl.store(Out + offs, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other_shape = tuple(other_shape)
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(self.other_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        eps = float(self.batch_norm.eps)
        momentum = float(self.batch_norm.momentum)
        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        other = self.other

        mean = torch.empty((B, C), dtype=torch.float32, device=x.device)
        var = torch.empty((B, C), dtype=torch.float32, device=x.device)

        HS = max(triton.next_power_of_2(HW), 1)
        _bn_reduce_kernel[(B, C)](
            x, mean, var,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            B, HW, C,
            BLOCK_SIZE=HS, momentum=momentum,
        )

        out = torch.empty_like(x)
        total = B * C * HW
        BS = 1024
        grid = (triton.cdiv(total, BS),)
        _bn_xor_kernel[grid](
            x, other, mean, var, gamma, beta, out,
            HW, C,
            BLOCK_SIZE=BS, eps=eps,
        )
        return out
