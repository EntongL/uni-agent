import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_clamp_kernel(x_ptr, y_ptr, out_ptr,
                         V,
                         clamp_min, clamp_max,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < V

    x = tl.load(x_ptr + row * V + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * V + offs, mask=mask, other=0.0)

    x = tl.clamp(x, clamp_min, clamp_max)

    xy = tl.sum(x * y)
    xx = tl.sum(x * x)
    yy = tl.sum(y * y)

    denom = tl.sqrt(xx * yy)
    denom = tl.maximum(denom, 1e-12)
    sim = xy / denom

    tl.store(out_ptr + row, sim)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        dim = self.similarity_dim
        N, V = x.shape
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((N,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(V)
        _cosine_clamp_kernel[(N,)](
            x, y, out,
            V,
            self.clamp_min, self.clamp_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
