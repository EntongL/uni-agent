import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_sim_kernel(x_ptr, y_ptr, out_ptr, dim,
                              clamp_min, clamp_max,
                              BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < dim
    x = tl.load(x_ptr + row * dim + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * dim + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    dot = tl.sum(x * y)
    x_norm = tl.sqrt(tl.sum(x * x))
    y_norm = tl.sqrt(tl.sum(y * y))
    sim = dot / (x_norm * y_norm + 1e-12)
    tl.store(out_ptr + row, sim)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        dim = x.shape[self.similarity_dim]
        out = torch.empty(x.shape[:-1], device=x.device, dtype=x.dtype)
        _clamp_cosine_sim_kernel[(x.shape[0],)](
            x, y, out, dim,
            self.clamp_min, self.clamp_max,
            BLOCK=128,
        )
        return out
