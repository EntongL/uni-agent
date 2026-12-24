import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rsqrt_kernel(X, Y, Out,
                         embedding_dim,
                         BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < embedding_dim

    x_ptrs = X + pid * embedding_dim + offs_e
    y_ptrs = Y + pid * embedding_dim + offs_e

    x = tl.load(x_ptrs, mask=mask_e, other=0.0)
    y = tl.load(y_ptrs, mask=mask_e, other=0.0)

    dot_xy = tl.sum(x * y)
    sum_x2 = tl.sum(x * x)
    sum_y2 = tl.sum(y * y)

    eps = 1e-8
    similarity = dot_xy / (tl.sqrt(sum_x2 + eps) * tl.sqrt(sum_y2 + eps))
    norm = tl.rsqrt(sum_x2 * sum_y2)
    result = similarity * norm

    out_ptr = Out + pid
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        batch_size = x.shape[0]
        embedding_dim = x.shape[1]
        out = torch.empty(batch_size, device=x.device, dtype=x.dtype)
        BLOCK_E = triton.next_power_of_2(embedding_dim)
        _cosine_rsqrt_kernel[(batch_size,)](x, y, out, embedding_dim, BLOCK_E=BLOCK_E)
        return out
