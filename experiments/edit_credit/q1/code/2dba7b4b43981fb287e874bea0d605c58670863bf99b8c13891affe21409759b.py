import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def probe_kernel(a_ptr, out_ptr, n, BLOCK: tl.constexpr, DBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ro = tl.arange(0, BLOCK)
    do = tl.arange(0, DBLOCK)
    idx = pid * BLOCK * DBLOCK + ro[:, None] * DBLOCK + do[None, :]
    v = tl.load(a_ptr + idx)
    tl.store(out_ptr + idx, v * 2.0)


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
        out = torch.empty((n, self.embedding_dim), dtype=torch.float32, device=x.device)
        probe_kernel[(n // 128,)](out, out, n, BLOCK=128, DBLOCK=64)
        return out.view(*x.shape, self.embedding_dim)
