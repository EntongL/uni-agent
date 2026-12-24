import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1_ptr, x2_ptr, sim_ptr, mask_ptr,
                   N, D, eps,
                   BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask_d = offs < D
    a = tl.load(x1_ptr + row * D + offs, mask=mask_d, other=0.0)
    b = tl.load(x2_ptr + row * D + offs, mask=mask_d, other=0.0)
    dot = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a) + eps)
    nb = tl.sqrt(tl.sum(b * b) + eps)
    sim = dot / (na * nb)
    tl.store(sim_ptr + row, sim)
    tl.store(mask_ptr + row, (sim == 1.0).to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x1, x2):
        eps = 1e-8
        N = x1.shape[0]
        D = self.vector_dim
        sim = torch.empty(N, device=x1.device, dtype=x1.dtype)
        mask = torch.empty(N, device=x1.device, dtype=torch.float32)
        BLOCK_D = max(16, triton.next_power_of_2(D))
        _cosine_kernel[(N,)](x1, x2, sim, mask, N, D, eps, BLOCK_D=BLOCK_D)
        return sim, mask
