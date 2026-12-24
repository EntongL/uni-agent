import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X, W, OUT,
                        eps,
                        MN, embedding_dim,
                        BLOCK_MN: tl.constexpr,
                        BLOCK_ED: tl.constexpr):
    pid_mn = tl.program_id(0)
    mn_offsets = pid_mn * BLOCK_MN + tl.arange(0, BLOCK_MN)
    ed_offsets = tl.arange(0, BLOCK_ED)

    x_ptrs = X + mn_offsets[:, None] * embedding_dim + ed_offsets[None, :]
    x_mask = (mn_offsets < MN)[:, None]
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)

    x_sin = tl.sin(x)

    # RMSNorm: mean of squares along embedding dim
    ss = tl.sum(x_sin * x_sin, axis=1) / embedding_dim
    rrms = tl.rsqrt(ss + eps)

    w = tl.load(W + ed_offsets)

    out = x_sin * rrms[:, None] * w[None, :]
    out_ptrs = OUT + mn_offsets[:, None] * embedding_dim + ed_offsets[None, :]
    tl.store(out_ptrs, out, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        x_shape = x.shape
        x_2d = x.reshape(-1, self.embedding_dim)
        MN, ED = x_2d.shape
        out = torch.empty_like(x_2d)
        BLOCK_MN = 16
        BLOCK_ED = triton.next_power_of_2(ED)
        grid = (triton.cdiv(MN, BLOCK_MN),)
        _sin_rmsnorm_kernel[grid](
            x_2d, self.weight, out,
            self.eps,
            MN, ED,
            BLOCK_MN=BLOCK_MN,
            BLOCK_ED=BLOCK_ED,
        )
        return out.reshape(x_shape)
