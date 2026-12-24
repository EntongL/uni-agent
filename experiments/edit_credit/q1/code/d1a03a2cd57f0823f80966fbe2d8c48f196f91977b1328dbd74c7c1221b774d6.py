import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1_ptr, x2_ptr, sim_ptr, mask_ptr, vector_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < vector_dim
    x1 = tl.load(x1_ptr + row * vector_dim + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + row * vector_dim + cols, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(x1 * x2, axis=0)
    norm1 = tl.sqrt(tl.sum(x1 * x1, axis=0))
    norm2 = tl.sqrt(tl.sum(x2 * x2, axis=0))
    denom = norm1 * norm2
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    tl.store(sim_ptr + row, sim)
    eq = (sim == 1.0)
    tl.store(mask_ptr + row, eq)


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        rows = x1.shape[0]
        vector_dim = self.vector_dim
        sim = torch.empty(rows, device=x1.device, dtype=torch.float32)
        mask = torch.empty(rows, device=x1.device, dtype=torch.bool)
        BLOCK = triton.next_power_of_2(vector_dim)
        _cosine_kernel[(rows,)](x1, x2, sim, mask, vector_dim, BLOCK=BLOCK)
        return sim, mask
