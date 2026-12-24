import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X, W, Y,
                        N,               # embedding_dim (last dim)
                        eps,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N + offs
    x = tl.load(X + base, mask=mask, other=0.0)
    x = tl.sin(x)
    ss = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(ss + eps)
    w = tl.load(W + offs, mask=mask, other=0.0)
    y = x * rstd * w
    tl.store(Y + base, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.register_buffer('weight', torch.ones(embedding_dim))

    def forward(self, x):
        N = self.embedding_dim
        x2d = x.reshape(-1, N)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        out = torch.empty(x2d.shape, device=x.device, dtype=x.dtype)
        rows = x2d.shape[0]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _sin_rmsnorm_kernel[(rows,)](x2d, self.weight, out, N, self.eps,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
