import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _cosine_rsqrt_norm_kernel(
    x_ptr, y_ptr, out_ptr,
    batch_size, embedding_dim,
    eps,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < embedding_dim
    base_x = x_ptr + row * embedding_dim
    base_y = y_ptr + row * embedding_dim
    x = tl.load(base_x + offs, mask=mask, other=0.0)
    y = tl.load(base_y + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)
    y = y.to(tl.float32)
    x2 = tl.sum(x * x)
    y2 = tl.sum(y * y)
    dot = tl.sum(x * y)
    # cosine similarity denom uses eps add inside each sqrt
    sim = dot / (tl.sqrt(x2 + eps) * tl.sqrt(y2 + eps))
    norm = tl.rsqrt(x2 * y2)
    out = sim * norm
    tl.store(out_ptr + row, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        batch_size = x.shape[0]
        embedding_dim = x.shape[1]
        out = torch.empty((batch_size,), device=x.device, dtype=x.dtype)
        BLOCK_E = triton.next_power_of_2(embedding_dim)
        _cosine_rsqrt_norm_kernel[(batch_size,)](
            x, y, out, batch_size, embedding_dim, 1e-8,
            BLOCK_E=BLOCK_E,
        )
        return out
