import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1_ptr, x2_ptr, sim_ptr, mask_ptr,
                   batch, D, eps,
                   BLOCK_D: tl.constexpr, BLOCK_B: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles BLOCK_B rows starting at pid*BLOCK_B
    row_start = pid * BLOCK_B
    for r in range(row_start, row_start + BLOCK_B, 1):
        if r < batch:
            offs = tl.arange(0, BLOCK_D)
            mask_d = offs < D
            a = tl.load(x1_ptr + r * D + offs, mask=mask_d, other=0.0)
            b = tl.load(x2_ptr + r * D + offs, mask=mask_d, other=0.0)
            dot = tl.sum(a * b)
            na = tl.sqrt(tl.sum(a * a) + eps)
            nb = tl.sqrt(tl.sum(b * b) + eps)
            sim = dot / (na * nb)
            tl.store(sim_ptr + r, sim)
            tl.store(mask_ptr + r, (sim == 1.0).to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        batch = x1.shape[0]
        D = self.vector_dim
        sim = torch.empty(batch, dtype=x1.dtype, device=x1.device)
        mask = torch.empty(batch, dtype=torch.bool, device=x1.device)
        BLOCK_D = max(16, triton.next_power_of_2(D))
        grid = (triton.cdiv(batch, 1),)
        _cosine_kernel[grid](
            x1, x2, sim, mask,
            batch, D, 1e-8,
            BLOCK_D=BLOCK_D, BLOCK_B=1,
            num_warps=4,
        )
        return sim, mask
