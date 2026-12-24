import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_kernel(x_ptr, y_ptr, out_ptr,
                         N,
                         clamp_min, clamp_max,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * N + offs, mask=mask, other=0.0)

    x = tl.clamp(x, clamp_min, clamp_max)

    # avoid divide-by-zero on the dot term
    safe_y = tl.where(y == 0.0, 1.0, y)

    dot = tl.sum(x * y, axis=0)
    nx = tl.sqrt(tl.sum(x * x, axis=0))
    ny = tl.sqrt(tl.sum(y * y, axis=0))
    denom = nx * ny
    safe_denom = tl.where(denom == 0.0, 1.0, denom)

    sim = dot / safe_denom
    sim = tl.where(denom == 0.0, 0.0, sim)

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

        B, N = x.shape
        out = torch.empty(B, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_cosine_kernel[(B,)](
            x, y, out,
            N,
            self.clamp_min, self.clamp_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
