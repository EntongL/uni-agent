import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(x_ptr, weight_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    x = tl.floor(x + 0.5)
    var = tl.sum(x * x) / N
    inv = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    y = x * inv * w
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.embedding_dim
        BLOCK = triton.next_power_of_2(N)
        _rmsnorm_kernel[(x.shape[0],)](
            x, self.weight, out, N, self.eps, BLOCK=BLOCK
        )
        return out
