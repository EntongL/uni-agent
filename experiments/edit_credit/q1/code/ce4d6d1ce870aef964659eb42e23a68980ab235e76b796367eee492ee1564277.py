import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(X, W, Out, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xptr = X + row * N + offs
    x = tl.load(xptr, mask=mask)
    x = tl.maximum(x, 0.0)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs, mask=mask)
    out = x * rstd * w
    outptr = Out + row * N + offs
    tl.store(outptr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_rmsnorm_kernel[(M,)](x, self.weight, out, self.eps, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
