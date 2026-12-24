import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1_ptr, x2_ptr, sim_ptr, mask_ptr,
                   N, D, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    a = tl.load(x1_ptr + pid * D + cols, mask=mask, other=0.0)
    b = tl.load(x2_ptr + pid * D + cols, mask=mask, other=0.0)
    dot = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a) + eps)
    nb = tl.sqrt(tl.sum(b * b) + eps)
    sim = dot / (na * nb)
    tl.store(sim_ptr + pid, sim)
    tl.store(mask_ptr + pid, (sim == 1.0))


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x1, x2):
        N, D = x1.shape
        device = x1.device
        similarity = torch.empty(N, device=device, dtype=x1.dtype)
        mask = torch.empty(N, device=device, dtype=torch.bool)
        BLOCK = triton.next_power_of_2(max(1, D))
        _cosine_kernel[(N,)](
            x1, x2, similarity, mask,
            N, D, 1e-8, BLOCK=BLOCK,
        )
        return similarity, mask
