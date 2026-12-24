import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, weight_ptr, out_ptr,
    clamp_min, clamp_max,
    embedding_dim, total_elements,
    BLOCK_X: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    x_start = pid * BLOCK_X
    x_off = tl.arange(0, BLOCK_X)
    x_mask = x_start + x_off < total_elements
    x_vals = tl.load(x_ptr + x_start + x_off, mask=x_mask, other=0.0)
    x_clamped = tl.maximum(tl.minimum(x_vals, clamp_max), clamp_min)
    idx = x_clamped.to(tl.int64)
    e_off = tl.arange(0, BLOCK_E)
    e_mask = e_off < embedding_dim
    # gather: out[i, j] = weight[idx[i], j]
    for i in range(BLOCK_X):
        row_idx = tl.load(x_ptr + x_start + i)
        row_clamped = tl.maximum(tl.minimum(row_idx, clamp_max), clamp_min)
        row_idx_int = row_clamped.to(tl.int64)
        vec = tl.load(weight_ptr + row_idx_int * embedding_dim + e_off, mask=e_mask, other=0.0)
        tl.store(out_ptr + (x_start + i) * embedding_dim + e_off, vec, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, x):
        x_flat = x.reshape(-1)
        numel = x_flat.numel()
        out = torch.empty((numel, self.embedding_dim), dtype=x_flat.dtype, device=x_flat.device)
        BLOCK_X = 128
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        grid = (triton.cdiv(numel, BLOCK_X),)
        _clamp_embedding_kernel[grid](
            x_flat, self.weight, out,
            self.clamp_min, self.clamp_max,
            self.embedding_dim, numel,
            BLOCK_X=BLOCK_X,
            BLOCK_E=BLOCK_E,
        )
        return out
