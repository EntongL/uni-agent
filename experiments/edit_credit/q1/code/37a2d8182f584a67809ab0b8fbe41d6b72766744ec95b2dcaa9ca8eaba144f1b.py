import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(
    x1_ptr, x2_ptr, sim_ptr, mask_ptr,
    dim, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask_rows = offs < dim
    base = offs * 0  # placeholder
    # each program handles one row (vector_dim = dim along last axis)
    # x shape: (num_rows, dim)
    row = offs
    # last axis length is the feature dim passed as `dim`
    f = tl.arange(0, BLOCK)
    fm = f < dim
    a = tl.load(x1_ptr + row * dim + f, mask=fm, other=0.0)
    b = tl.load(x2_ptr + row * dim + f, mask=fm, other=0.0)
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    a_norm = tl.sqrt(tl.sum(a * a, axis=0) + eps)
    b_norm = tl.sqrt(tl.sum(b * b, axis=0) + eps)
    sim = tl.sum(a * b, axis=0) / (a_norm * b_norm)
    tl.store(sim_ptr + row, sim, mask=mask_rows)
    eq = sim == 1.0
    tl.store(mask_ptr + row, eq, mask=mask_rows)


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x1, x2):
        dim = self.vector_dim
        num_rows = x1.numel() // dim
        eps = 1e-8
        sim = torch.empty(num_rows, dtype=x1.dtype, device=x1.device)
        mask = torch.empty(num_rows, dtype=torch.bool, device=x1.device)
        BLOCK = max(16, triton.next_power_of_2(dim))
        grid = (num_rows,)
        _cosine_kernel[grid](
            x1, x2, sim, mask,
            dim, eps,
            BLOCK=BLOCK,
        )
        return sim, mask
