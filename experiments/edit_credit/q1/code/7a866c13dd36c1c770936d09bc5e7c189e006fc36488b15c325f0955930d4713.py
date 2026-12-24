import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(X, W, OUT, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    ms = tl.sum(x * x, 0) / N
    rstd = 1.0 / tl.sqrt(ms + eps)
    w = tl.load(W + offs, mask=mask, other=0.0)
    y = x * rstd * w
    tl.store(OUT + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.rms_norm = nn.RMSNorm(embedding_dim, eps)

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        w = self.rms_norm.weight
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_rmsnorm_kernel[(B,)](x, w, out, self.eps, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
