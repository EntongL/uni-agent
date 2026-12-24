import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_kernel(x_ptr, y_ptr, out_ptr, clamp_min, clamp_max, vector_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < vector_dim
    x = tl.load(x_ptr + row * vector_dim + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * vector_dim + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_y = tl.sqrt(tl.sum(y * y))
    sim = dot / (norm_x * norm_y)
    tl.store(out_ptr + row, sim)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        _clamp_cosine_kernel[(x.shape[0],)](
            x, y, out, self.clamp_min, self.clamp_max, x.shape[1],
            BLOCK=128,
        )
        return out
