import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_max_kernel(x1_ptr, x2_ptr, out_ptr, N, dim: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, dim)
    a = tl.load(x1_ptr + row * N + offs)
    b = tl.load(x2_ptr + row * N + offs)
    dot = tl.sum(a * b)
    norm_a = tl.sqrt(tl.sum(a * a))
    norm_b = tl.sqrt(tl.sum(b * b))
    denom = norm_a * norm_b
    sim = tl.where(denom == 0, 0.0, dot / denom)
    result = tl.maximum(sim, 0.5)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, vector_dimension):
        super().__init__()
        self.vector_dimension = vector_dimension

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty(x1.shape[0], dtype=x1.dtype, device=x1.device)
        N = x1.shape[1]
        _cosine_max_kernel[(x1.shape[0],)](x1, x2, out, N, dim=N)
        return out
