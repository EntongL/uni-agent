import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_cosine_kernel(x_ptr, vector_ptr, scalar_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x: [M, N], vector: [N]
    # result = cosine_similarity(max(x, vector), vector) * scalar
    # cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))
    # a = max(x, vector), b = vector
    # Since a = max(x, vector) >= vector elementwise, and vector is fixed.
    # We need: dot(a, vector) / (norm(a) * norm(vector))
    # a depends on x row, so we compute per-row.
    # But the output is a scalar (cosine_similarity over the whole flattened tensor? No.)
    # F.cosine_similarity(x, self.vector) where x is [M, N] and vector is [N]
    # cosine_similarity broadcasts: computes over last dim, so output is [M]
    # Wait, reference: x is [64, 128], vector is [128].
    # torch.maximum(x, self.vector) -> [64, 128]
    # F.cosine_similarity(x, self.vector) -> computes over dim=-1, output [64]
    # Then x * self.scalar -> [64]
    # So output is [M] = [64]
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x_row = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    vec = tl.load(vector_ptr + offs, mask=mask, other=0.0)
    a = tl.maximum(x_row, vec)
    dot_av = tl.sum(a * vec)
    norm_a = tl.sqrt(tl.sum(a * a))
    norm_v = tl.sqrt(tl.sum(vec * vec))
    cos_sim = dot_av / (norm_a * norm_v)
    scalar = tl.load(scalar_ptr)
    tl.store(out_ptr + row, cos_sim * scalar)


class ModelNew(nn.Module):
    def __init__(self, vector_size, scalar_value):
        super(ModelNew, self).__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.scalar = nn.Parameter(torch.tensor(scalar_value))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _max_cosine_kernel[(M,)](x, self.vector, self.scalar, out, N, BLOCK=BLOCK)
        return out
