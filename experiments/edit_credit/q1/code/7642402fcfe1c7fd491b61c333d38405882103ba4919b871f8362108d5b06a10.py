import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_row_kernel(Xp, Wp, Bp, Op, eps, N, BLOCK_SIZE: tl.constexpr):
    # Xp points to a contiguous 1-D row of N elements.
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    x = tl.load(Xp + idx, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(Wp + idx, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Bp + idx, mask=mask, other=0.0).to(tl.float32)

    y = (x - mean) * rstd * w + b
    tl.store(Op + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))
        self.bias = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x):
        x = torch.squeeze(x)
        N = x.numel()
        xc = x.reshape(-1).contiguous()

        out = torch.empty_like(x)
        out_flat = out.reshape(-1).contiguous()

        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_row_kernel[(1,)](
            xc, self.weight, self.bias, out_flat, self.eps, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
