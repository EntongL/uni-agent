import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rsqrt_kernel(X_ptr, Y_ptr, Out_ptr,
                         embedding_dim,
                         eps,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * embedding_dim + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < embedding_dim

    x = tl.load(X_ptr + offs, mask=mask)
    y = tl.load(Y_ptr + offs, mask=mask)

    x_y = tl.sum(x * y, axis=0)
    x_sq = tl.sum(x * x, axis=0)
    y_sq = tl.sum(y * y, axis=0)

    # F.cosine_similarity(x, y, dim=1, eps=1e-8)
    # = sum(x*y) / (sqrt(sum(x^2) + eps) * sqrt(sum(y^2) + eps))
    similarity = x_y / (tl.sqrt(x_sq + eps) * tl.sqrt(y_sq + eps))

    # norm = rsqrt(sum(x^2) * sum(y^2))
    norm = tl.rsqrt(x_sq * y_sq)

    result = similarity * norm
    tl.store(Out_ptr + pid, result)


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
            1e-8,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
