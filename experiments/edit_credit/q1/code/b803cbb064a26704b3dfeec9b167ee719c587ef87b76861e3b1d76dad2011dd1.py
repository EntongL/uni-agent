import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(X, OUT, C, M, eps, W, B, BLOCK_M: tl.constexpr):
    # One program per (b, c) channel.  BatchNorm2d over the M spatial elements
    # of channel c (batch b), then the reference's per-channel reduction
    # torch.prod(bn, dim=1, keepdim=True) over the same spatial dim, computed
    # with a numerically stable log-sum-exp.  Single Triton launch with real
    # tl.load / tl.store; returns [B, C, 1].
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * C + c) * M
    offs = tl.arange(0, BLOCK_M)

    # pass 1: mean and variance over the M spatial elements
    s = tl.zeros((BLOCK_M,), tl.float32)
    ss = tl.zeros((BLOCK_M,), tl.float32)
    for start in range(0, M, BLOCK_M):
        cur = start + offs
        x = tl.load(X + base + cur, mask=cur < M, other=0.0)
        s += x
        ss += x * x
    mean = tl.sum(s, axis=0) / M
    var = tl.sum(ss, axis=0) / M - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + c)
    beta = tl.load(B + c)

    # pass 2: normalize and accumulate the per-channel product via log-sum-exp
    m = tl.full((), -float("inf"), tl.float32)
    lse = tl.full((), -float("inf"), tl.float32)
    for start in range(0, M, BLOCK_M):
        cur = start + offs
        mask = cur < M
        x = tl.load(X + base + cur, mask=mask, other=0.0)
        y = (x - mean) * inv_std * w + beta
        ly = tl.where(mask, tl.log(y), -float("inf"))
        m_new = tl.maximum(m, tl.max(ly, axis=0))
        lse = m_new + tl.log(tl.exp(lse - m_new) + tl.sum(tl.exp(ly - m_new), axis=0))
        m = m_new

    tl.store(OUT + b * C + c, tl.exp(lse))


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine,
            track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        M = H * W
        x3d = x.reshape(B, C, M)

        bn = self.batchnorm2d
        eps = float(bn.eps)
        if bn.affine:
            w = bn.weight
            beta = bn.bias
        else:
            w = torch.ones(C, dtype=x.dtype, device=x.device)
            beta = torch.zeros(C, dtype=x.dtype, device=x.device)

        out = torch.empty(B, C, 1, dtype=x.dtype, device=x.device)
        _bn2d_prod_kernel[(B, C)](x3d, out, C, M, eps, w, beta, BLOCK_M=1024)
        return out


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [3]
