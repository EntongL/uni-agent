import torch
import torch.nn as nn
import triton
import triton.language as tl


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
        # Reproduce nn.Embedding default init: N(0,1) in the same call order
        # (num_embeddings * embedding_dim elements, row-major) as the reference.
        self.weight = torch.empty(
            (num_embeddings, embedding_dim),
            dtype=torch.float32,
            device='cpu',
        )
        self.weight.normal_(mean=0.0, std=1.0)

    def forward(self, x):
        clamp_min = float(self.clamp_min)
        clamp_max = float(self.clamp_max)
        num_embeddings = self.num_embeddings
        embedding_dim = self.embedding_dim
        weight = self.weight
        dev = x.device
        shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()

        idx = torch.empty((N,), dtype=torch.int32, device=dev)
        out = torch.empty((N, embedding_dim), dtype=torch.float32, device=dev)

        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _clamp_kernel[grid](x_flat, idx, clamp_min, clamp_max, N, BLOCK=BLOCK)

        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        grid2 = (N,)
        _gather_kernel[grid2](idx, weight, out, embedding_dim, BLOCK=BLOCK_DIM)

        return out.reshape(*shape, embedding_dim)
