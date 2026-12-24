import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    clamp_min,
    clamp_max,
    n_elem,
    E,
    D,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xv = tl.load(x_ptr + offs, mask=mask)
    xv = tl.maximum(xv, clamp_min)
    xv = tl.minimum(xv, clamp_max)
    idx = xv.to(tl.int32)
    idx = tl.maximum(idx, 0)
    idx = tl.minimum(idx, E - 1)
    for d in tl.range(0, D):
        val = tl.load(weight_ptr + idx * D + d, mask=mask)
        tl.store(out_ptr + offs * D + d, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        E = self.num_embeddings
        D = self.embedding_dim
        out = torch.empty(x.shape + (D,), dtype=weight.dtype, device=x.device)
        x_flat = x.reshape(-1)
        n_elem = x_flat.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _clamp_gather_kernel[grid](
            x_flat,
            weight,
            out,
            self.clamp_min,
            self.clamp_max,
            n_elem,
            E,
            D,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
