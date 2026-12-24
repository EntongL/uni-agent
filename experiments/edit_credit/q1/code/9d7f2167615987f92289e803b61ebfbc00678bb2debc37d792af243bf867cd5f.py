import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, emb_ptr, out_ptr,
    clamp_min, clamp_max, num_embeddings, embedding_dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = embedding_dim
    row = pid // cols
    col0 = (pid % cols) * BLOCK
    if row >= num_embeddings:
        return
    cols_off = col0 + tl.arange(0, BLOCK)
    mask = cols_off < cols
    row_vals = tl.load(x_ptr + row * 128 + tl.arange(0, 128))
    clamped = tl.where(row_vals < clamp_min, clamp_min, row_vals)
    clamped = tl.where(clamped > clamp_max, clamp_max, clamped)
    idx = tl.min(clamped, 0).to(tl.int32)
    vals = tl.load(emb_ptr + idx * cols + cols_off, mask=mask, other=0)
    tl.store(out_ptr + row * cols + cols_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer('emb_weight', torch.empty(num_embeddings, embedding_dim))

    def forward(self, x):
        rows = self.num_embeddings
        cols = self.embedding_dim
        out = torch.empty(rows, cols, device=x.device, dtype=torch.float32)
        grid = (rows * cols,)
        _clamp_embedding_kernel[grid](
            x, self.emb_weight, out,
            self.clamp_min, self.clamp_max, rows, cols,
            BLOCK=cols,
        )
        return out
