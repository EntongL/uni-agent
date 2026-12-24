import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, emb_ptr, out_ptr,
    clamp_min, clamp_max, embedding_dim,
    x_rows, x_cols,
    BLOCK_E: tl.constexpr, BLOCK_X: tl.constexpr,
):
    # Each program handles one (row, col) position of x, writing embedding_dim outputs.
    pid = tl.program_id(0)
    cols = embedding_dim
    pos = pid  # linear index into x (rows*cols)
    xval = tl.load(x_ptr + pos)
    clamped = tl.where(xval < clamp_min, clamp_min, xval)
    clamped = tl.where(clamped > clamp_max, clamp_max, clamped)
    idx = clamped.to(tl.int32)
    e_off = tl.arange(0, BLOCK_E)
    mask = e_off < cols
    vals = tl.load(emb_ptr + idx * cols + e_off, mask=mask, other=0)
    tl.store(out_ptr + pos * cols + e_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer('emb_weight', torch.empty(num_embeddings, embedding_dim))

    def forward(self, x):
        rows, cols = x.shape
        edim = self.embedding_dim
        out = torch.empty(rows, cols, edim, device=x.device, dtype=torch.float32)
        grid = (rows * cols,)
        _clamp_embedding_kernel[grid](
            x, self.emb_weight, out,
            self.clamp_min, self.clamp_max, edim,
            rows, cols,
            BLOCK_E=triton.next_power_of_2(edim), BLOCK_X=128,
        )
        return out
