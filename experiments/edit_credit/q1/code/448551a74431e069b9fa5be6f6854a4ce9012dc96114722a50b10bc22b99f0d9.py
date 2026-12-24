import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1_ptr, x2_ptr, out_ptr, mask_ptr, dim, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim
    a = tl.load(x1_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(a * b, axis=0)
    na = tl.sqrt(tl.sum(a * a, axis=0) + eps)
    nb = tl.sqrt(tl.sum(b * b, axis=0) + eps)
    sim = dot / (na * nb)
    tl.store(out_ptr + row, sim)
    tl.store(mask_ptr + row, sim == 1.0)


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x1, x2):
        dim = self.vector_dim
        rows = x1.numel() // dim
        out = torch.empty_like(x1)
        mask = torch.empty(rows, dtype=torch.bool, device=x1.device)
        BLOCK = triton.next_power_of_2(max(dim, 1))
        _cosine_kernel[(rows,)](x1, x2, out, mask, dim, 1e-8, BLOCK=BLOCK)
        return out, mask
