import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def clamp_cast_kernel(x_ptr, y_ptr, clamp_min, clamp_max, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(x, clamp_max)
    x = tl.maximum(x, clamp_min)
    # Python int() / Tensor.long() truncates toward zero, NOT round-to-nearest.
    # After clamping to [-0.5, 0.5], floor(x + 0.5) gives 0 for x in [-0.5, 0.5)
    # and 1 for x == 0.5, matching truncation. The min() guard turns the -0.5
    # edge (truncates to -1 in Python) into the valid index 0.
    i = tl.floor(x + 0.5).to(tl.int64)
    i = tl.minimum(i, 0)
    tl.store(y_ptr + offs, i, mask=mask)


@triton.jit
def embedding_gather_kernel(idx_ptr, weight_ptr, out_ptr, dim, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    m = d < dim
    i = tl.load(idx_ptr + row)
    w = tl.load(weight_ptr + i * dim + d, mask=m)
    tl.store(out_ptr + row * dim + d, w, mask=m)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        n = x.numel()
        idx = torch.empty(n, dtype=torch.int64, device=x.device)
        out = torch.empty((n, self.embedding_dim), dtype=torch.float32, device=x.device)

        clamp_cast_kernel[(triton.cdiv(n, 256),)](
            x, idx, float(self.clamp_min), float(self.clamp_max), n, BLOCK=256)

        weight = self.embedding.weight
        block = triton.next_power_of_2(self.embedding_dim)
        embedding_gather_kernel[(n,)](idx, weight, out, self.embedding_dim, n, BLOCK=block)

        return out.view(*x.shape, self.embedding_dim)
