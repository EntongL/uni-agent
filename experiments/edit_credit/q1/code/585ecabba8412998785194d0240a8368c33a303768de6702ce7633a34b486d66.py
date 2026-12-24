import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_kernel(x_ptr, y_ptr, out_ptr, vector_dim,
                          clamp_min, clamp_max,
                          num_rows, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    # load x row, clamp it
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < vector_dim
    x = tl.load(x_ptr + row * vector_dim + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    y = tl.load(y_ptr + row * vector_dim + cols, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_y = tl.sqrt(tl.sum(y * y))
    denom = norm_x * norm_y
    # cosine similarity; guard against zero denom
    result = tl.where(denom == 0, 0.0, dot / denom)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        vector_dim = x.shape[1]
        BLOCK_DIM = 128
        if vector_dim > BLOCK_DIM:
            BLOCK_DIM = triton.next_power_of_2(vector_dim)
        grid = (x.shape[0],)
        _clamp_cosine_kernel[grid](
            x, y, out, vector_dim,
            self.clamp_min, self.clamp_max,
            x.shape[0], BLOCK_DIM=BLOCK_DIM,
        )
        return out
