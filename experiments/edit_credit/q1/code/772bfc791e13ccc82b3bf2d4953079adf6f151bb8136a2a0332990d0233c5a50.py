import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    raw = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    a = tl.maximum(raw, 0.0)
    amask = tl.where(mask, 1.0, 0.0)

    a2 = a * a
    ss = tl.sum(tl.where(mask, a2, 0.0), axis=0)
    rstd = 1.0 / tl.sqrt(ss / N + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    y = a * rstd * w
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.embedding_dim, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = self.embedding_dim
        M = x.shape[0]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_rmsnorm_kernel[(M,)](x, self.weight, out, N, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
