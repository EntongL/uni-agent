import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rsqrt_kernel(X_ptr, Y_ptr, Out_ptr,
                         embedding_dim,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = X_ptr + row * embedding_dim
    y_base = Y_ptr + row * embedding_dim

    mask = tl.arange(0, BLOCK_SIZE) < embedding_dim
    x = tl.load(x_base + tl.arange(0, BLOCK_SIZE), mask=mask)
    y = tl.load(y_base + tl.arange(0, BLOCK_SIZE), mask=mask)

    dot_xy = tl.sum(x * y)
    sum_x2 = tl.sum(x * x)
    sum_y2 = tl.sum(y * y)

    eps = 1e-8
    similarity = dot_xy / (tl.sqrt(sum_x2 + eps) * tl.sqrt(sum_y2 + eps))
    norm = tl.rsqrt(sum_x2 * sum_y2)
    result = similarity * norm

    tl.store(Out_ptr + row, result)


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
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
