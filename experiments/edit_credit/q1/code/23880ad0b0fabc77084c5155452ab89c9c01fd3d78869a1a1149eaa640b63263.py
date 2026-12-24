import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1_ptr, x2_ptr, sim_ptr, mask_ptr,
                   vector_dim, eps,
                   BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    dmask = offs < vector_dim
    a = tl.load(x1_ptr + row * vector_dim + offs, mask=dmask, other=0.0)
    b = tl.load(x2_ptr + row * vector_dim + offs, mask=dmask, other=0.0)
    dot = tl.sum(a * b, axis=0)
    na = tl.sqrt(tl.sum(a * a, axis=0))
    nb = tl.sqrt(tl.sum(b * b, axis=0))
    denom = na * nb
    denom = tl.where(denom == 0.0, eps, denom)
    sim = dot / denom
    tl.store(sim_ptr + row, sim)
    tl.store(mask_ptr + row, (sim == 1.0).to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim
        self.eps = 1e-8

    def forward(self, x1, x2):
        device = x1.device
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        rows = x1.shape[0]
        sim = torch.empty(rows, device=device, dtype=x1.dtype)
        mask = torch.empty(rows, device=device, dtype=torch.bool)
        BLOCK_D = triton.next_power_of_2(self.vector_dim)
        _cosine_kernel[(rows,)](
            x1, x2, sim, mask,
            self.vector_dim, self.eps,
            BLOCK_D=BLOCK_D,
        )
        return sim, mask
