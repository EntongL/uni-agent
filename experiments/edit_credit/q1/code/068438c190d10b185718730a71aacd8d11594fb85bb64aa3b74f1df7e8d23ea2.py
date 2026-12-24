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
    a = tl.load(x1_ptr + pid * D + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + pid * D + cols, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(a * b)
    denom = tl.sqrt(tl.sum(a * a) * tl.sum(b * b) + eps)
    sim = dot / denom
    # torch.nn.functional.cosine_similarity saturates to exactly +/-1.0
    sim = tl.minimum(tl.maximum(sim, -1.0), 1.0)
    tl.store(sim_ptr + pid, sim)
    # Store the boolean comparison as an int8; cast to torch.bool in forward.
    tl.store(mask_ptr + pid, (sim == 1.0).to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x1, x2):
        N, D = x1.shape
        device = x1.device
        similarity = torch.empty(N, device=device, dtype=x1.dtype)
        mask = torch.empty(N, device=device, dtype=torch.int8)
        BLOCK = triton.next_power_of_2(D)
        _cosine_kernel[(N,)](
            x1, x2, similarity, mask,
            N, D, 1e-8, BLOCK=BLOCK,
        )
        return similarity, mask.to(torch.bool)
