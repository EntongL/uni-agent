import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_sim_kernel(x_ptr, y_ptr, out_ptr,
                              clamp_min, clamp_max,
                              vector_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * vector_dim
    y_base = y_ptr + row * vector_dim

    dot_xy = tl.zeros((), dtype=tl.float32)
    dot_yy = tl.zeros((), dtype=tl.float32)
    for off in range(0, vector_dim, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < vector_dim
        xv = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
        yv = tl.load(y_base + cols, mask=mask, other=0.0).to(tl.float32)
        xv = tl.minimum(tl.maximum(xv, clamp_min), clamp_max)
        dot_xy += tl.sum(xv * yv)
        dot_yy += tl.sum(yv * yv)

    dot_xx = tl.zeros((), dtype=tl.float32)
    for off in range(0, vector_dim, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < vector_dim
        xv = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
        xv = tl.minimum(tl.maximum(xv, clamp_min), clamp_max)
        dot_xx += tl.sum(xv * xv)

    denom = tl.sqrt(dot_xx) * tl.sqrt(dot_yy)
    result = tl.where(denom != 0, dot_xy / denom, 0.0)
    tl.store(out_ptr + row, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        _clamp_cosine_sim_kernel[(x.shape[0],)](
            x, y, out, self.clamp_min, self.clamp_max,
            y.shape[1], BLOCK=128,
        )
        return out
