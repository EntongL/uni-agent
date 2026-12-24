import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_kernel(x_ptr, out_ptr, N, clamp_min, clamp_max, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(tl.minimum(x, clamp_max), clamp_min)
    idx = x.to(tl.int64)
    tl.store(out_ptr + offs, idx, mask=mask)


@triton.jit
def _gather_kernel(w_ptr, idx_ptr, out_ptr, dim, N, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    n_mask = n_offs < N
    d_mask = d_offs < dim
    mask2d = n_mask[:, None] & d_mask[None, :]
    idx = tl.load(idx_ptr + n_offs, mask=n_mask, other=0)
    row = tl.load(w_ptr + idx[:, None] * dim + d_offs[None, :], mask=mask2d, other=0.0)
    tl.store(out_ptr + n_offs[:, None] * dim + d_offs[None, :], row, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1)
        N = x2d.numel()
        idx = torch.empty((N,), device=x.device, dtype=torch.long)
        BLOCK_SIZE = 256
        _clamp_cast_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
            x2d, idx, N, self.clamp_min, self.clamp_max, BLOCK_SIZE=BLOCK_SIZE
        )
        out = torch.empty((N, self.embedding_dim), device=x.device, dtype=x.dtype)
        BLOCK_N = 16
        BLOCK_D = 32
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(self.embedding_dim, BLOCK_D))
        _gather_kernel[grid](self.embedding.weight, idx, out, self.embedding_dim, N,
                             BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
        return out.reshape(orig_shape + (self.embedding_dim,))
