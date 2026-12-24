import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(X, W, Out,
                         N, eps,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N
    x = tl.load(X + base + offs, mask=mask)
    # relu first, exactly like reference: x = relu(x)
    xr = tl.maximum(x, 0.0)
    # rms over the (post-relu) row
    ssq = tl.sum(xr * xr, axis=0)
    var = ssq / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs, mask=mask)
    y = xr * rstd * w
    tl.store(Out + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        # RMSNorm learnable weight, initialized to ones like nn.RMSNorm
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = self.embedding_dim
        x2 = x.reshape(-1, N)
        M = x2.shape[0]
        out = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_rmsnorm_kernel[(M,)](x2, self.weight, out, N, self.eps,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(shape)
