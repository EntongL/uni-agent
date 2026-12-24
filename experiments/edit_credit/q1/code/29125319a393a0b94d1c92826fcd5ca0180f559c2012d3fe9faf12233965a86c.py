import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    idx = tl.load(indices_ptr + e)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < embedding_dim

    src = weight_ptr + idx * embedding_dim + offs_d
    vals = tl.load(src, mask=d_mask, other=0.0)

    dst = out_ptr + e * embedding_dim + offs_d
    tl.store(dst, vals, mask=d_mask)


@triton.jit
def _magnitude_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    neg = vals < 0
    mags = tl.where(neg, -vals, vals)
    tl.store(out_ptr + offs, mags, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        ids = x.reshape(-1)
        weight = self.embedding.weight
        n = ids.numel()
        gathered = torch.empty(
            (n, self.embedding_dim),
            dtype=weight.dtype,
            device=weight.device,
        )
        BLOCK_E = 8
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _embedding_gather_kernel[(triton.cdiv(n, BLOCK_E),)](
            weight,
            ids,
            gathered,
            self.embedding_dim,
            BLOCK_E=BLOCK_E,
            BLOCK_D=BLOCK_D,
        )
        out = torch.empty_like(gathered)
        total = n * self.embedding_dim
        BLOCK_SIZE = 1024
        _magnitude_kernel[(triton.cdiv(total, BLOCK_SIZE),)](
            gathered,
            out,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
