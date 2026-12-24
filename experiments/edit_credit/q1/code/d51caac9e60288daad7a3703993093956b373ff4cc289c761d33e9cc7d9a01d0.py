import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rsqrt_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    embedding_dim,
    eps,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < embedding_dim

    x = tl.load(x_ptr + row * embedding_dim + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * embedding_dim + offs, mask=mask, other=0.0)

    dot_xy = tl.sum(x * y)
    sum_x2 = tl.sum(x * x)
    sum_y2 = tl.sum(y * y)

    # F.cosine_similarity(x, y, dim=1, eps=eps):
    # dot / (sqrt(sum_x2 + eps) * sqrt(sum_y2 + eps))
    denom = tl.sqrt(sum_x2 + eps) * tl.sqrt(sum_y2 + eps)
    similarity = dot_xy / denom

    # norm = rsqrt(sum_x2 * sum_y2)
    norm = tl.rsqrt(sum_x2 * sum_y2)

    out = similarity * norm
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((batch_size,), device=x.device, dtype=x.dtype)

        BLOCK_E = triton.next_power_of_2(embedding_dim)
        _cosine_rsqrt_kernel[(batch_size,)](
            x, y, out,
            embedding_dim,
            1e-8,
            BLOCK_E=BLOCK_E,
        )
        return out
