import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(
    x1_ptr, x2_ptr, sim_ptr,
    dim, eps,
    BLOCK: tl.constexpr,
):
    # One program per row. The feature axis (length dim) is reduced.
    row = tl.program_id(0)
    f = tl.arange(0, BLOCK)
    fm = f < dim
    a = tl.load(x1_ptr + row * dim + f, mask=fm, other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + row * dim + f, mask=fm, other=0.0).to(tl.float32)
    a_norm = tl.sqrt(tl.sum(a * a, axis=0) + eps)
    b_norm = tl.sqrt(tl.sum(b * b, axis=0) + eps)
    sim = tl.sum(a * b, axis=0) / (a_norm * b_norm)
    tl.store(sim_ptr + row, sim.to(sim_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x1, x2):
        dim = self.vector_dim
        num_rows = x1.numel() // dim
        eps = 1e-8
        sim = torch.empty(num_rows, dtype=x1.dtype, device=x1.device)
        BLOCK = max(16, triton.next_power_of_2(dim))
        _cosine_kernel[(num_rows,)](
            x1, x2, sim,
            dim, eps,
            BLOCK=BLOCK,
        )
        mask = torch.eq(sim, 1.0).to(x1.dtype)
        return sim, mask
