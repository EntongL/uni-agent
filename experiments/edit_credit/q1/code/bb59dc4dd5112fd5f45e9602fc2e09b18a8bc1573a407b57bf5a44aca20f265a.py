import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _init_weight_kernel(w_ptr, num_embeddings, embedding_dim, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    N = num_embeddings * embedding_dim
    mask = offs < N
    w = tl.rand(seed + offs)
    tl.store(w_ptr + offs, w, mask=mask)


@triton.jit
def _clamp_kernel(x_ptr, out_ptr, clamp_min, clamp_max, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(tl.minimum(x, clamp_max), clamp_min)
    idx = y.to(tl.int32)
    tl.store(out_ptr + offs, idx, mask=mask)


@triton.jit
def _gather_kernel(idx_ptr, w_ptr, out_ptr, embedding_dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    dim_offs = tl.arange(0, BLOCK)
    mask = dim_offs < embedding_dim
    idx = tl.load(idx_ptr + pid)
    wrow = tl.load(w_ptr + idx * embedding_dim + dim_offs, mask=mask)
    tl.store(out_ptr + pid * embedding_dim + dim_offs, wrow, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.seed = 20261209

    def forward(self, x):
        clamp_min = float(self.clamp_min)
        clamp_max = float(self.clamp_max)
        num_embeddings = self.num_embeddings
        embedding_dim = self.embedding_dim
        dev = x.device
        shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()

        weight = torch.empty(
            (num_embeddings, embedding_dim), dtype=torch.float32, device=dev)
        idx = torch.empty((N,), dtype=torch.int32, device=dev)
        out = torch.empty((N, embedding_dim), dtype=torch.float32, device=dev)

        NW = num_embeddings * embedding_dim
        _init_weight_kernel[(triton.cdiv(NW, 256),)](
            weight, num_embeddings, embedding_dim, self.seed, BLOCK=256)

        _clamp_kernel[(triton.cdiv(N, 256),)](
            x_flat, idx, clamp_min, clamp_max, N, BLOCK=256)

        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _gather_kernel[(N,)](idx, weight, out, embedding_dim, BLOCK=BLOCK_DIM)

        return out.reshape(*shape, embedding_dim)
