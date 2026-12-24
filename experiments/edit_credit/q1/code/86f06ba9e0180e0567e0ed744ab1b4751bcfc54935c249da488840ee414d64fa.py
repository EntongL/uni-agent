import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # relu
    # sum of squares over embedding dim
    ss = tl.sum(x * x, axis=0)
    ms = ss / N
    rstd = 1.0 / tl.sqrt(ms + eps)
    y = x * rstd
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_rmsnorm_kernel[(M,)](
            x, out, M, N, self.eps, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
