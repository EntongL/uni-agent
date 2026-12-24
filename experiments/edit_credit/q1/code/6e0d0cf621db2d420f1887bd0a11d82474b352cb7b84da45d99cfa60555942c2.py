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
    mn_start = pid_mn * BLOCK_MN
    mn_mask = mn_start + tl.arange(0, BLOCK_MN) < MN
    ed_offs = tl.arange(0, BLOCK_ED)

    x_ptrs = X + mn_start[:, None] * embedding_dim + ed_offs[None, :]
    mask2d = mn_mask[:, None] & (ed_offs[None, :] < embedding_dim)
    x = tl.load(x_ptrs, mask=mask2d, other=0.0)

    sx = tl.sin(x)
    ssq = tl.sum(sx * sx, axis=1) / embedding_dim
    rms = tl.rsqrt(ssq + eps)

    w = tl.load(W + ed_offs, mask=(ed_offs < embedding_dim), other=0.0)

    out = sx * rms[:, None] * w[None, :]
    out_ptrs = OUT + mn_start[:, None] * embedding_dim + ed_offs[None, :]
    tl.store(out_ptrs, out, mask=mask2d)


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
            self.eps, MN, ED,
            BLOCK_MN=BLOCK_MN, BLOCK_ED=BLOCK_ED,
        )
        return out.reshape(x_shape)
