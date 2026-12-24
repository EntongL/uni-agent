import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rsqrt_kernel(X, Y, Out,
                         embedding_dim,
                         eps: tl.constexpr,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * embedding_dim + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < embedding_dim
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    x2 = tl.where(mask, x * x, 0.0)
    y2 = tl.where(mask, y * y, 0.0)
    xy = tl.where(mask, x * y, 0.0)
    sum_x2 = tl.sum(x2, axis=0)
    sum_y2 = tl.sum(y2, axis=0)
    sum_xy = tl.sum(xy, axis=0)
    # F.cosine_similarity(x, y, dim=1, eps=1e-8)
    # = sum(x*y) / (sqrt(sum(x^2) + eps) * sqrt(sum(y^2) + eps))
    similarity = sum_xy / (tl.sqrt(sum_x2 + eps) * tl.sqrt(sum_y2 + eps))
    # norm = rsqrt(sum(x^2) * sum(y^2))
    norm = tl.rsqrt(sum_x2 * sum_y2)
    result = similarity * norm
    out_offs = pid
    tl.store(Out + out_offs, result)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        batch_size = x.shape[0]
        embedding_dim = x.shape[1]
        out = torch.empty(batch_size, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(embedding_dim)
        _cosine_rsqrt_kernel[(batch_size,)](
            x, y, out,
            embedding_dim,
            eps=1e-8,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
