import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, weight_ptr, out_ptr,
    clamp_min, clamp_max,
    embedding_dim, total_elements,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    n_start = pid * BLOCK_N
    n_off = tl.arange(0, BLOCK_N)
    n_mask = n_start + n_off < total_elements
    x_vals = tl.load(x_ptr + n_start + n_off, mask=n_mask, other=0.0)
    x_clamped = tl.maximum(tl.minimum(x_vals, clamp_max), clamp_min)
    idx = x_clamped.to(tl.int32)
    e_off = tl.arange(0, BLOCK_E)
    e_mask = e_off < embedding_dim
    # 2D gather: out[n, e] = weight[idx[n], e]
    weights = tl.load(weight_ptr + idx[:, None] * embedding_dim + e_off[None, :],
                      mask=n_mask[:, None] & e_mask[None, :], other=0.0)
    tl.store(out_ptr + (n_start + n_off)[:, None] * embedding_dim + e_off[None, :],
             weights, mask=n_mask[:, None] & e_mask[None, :])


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
        BLOCK_N = 64
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        grid = (triton.cdiv(numel, BLOCK_N),)
        _clamp_embedding_kernel[grid](
            x_flat, self.weight, out,
            self.clamp_min, self.clamp_max,
            self.embedding_dim, numel,
            BLOCK_N=BLOCK_N,
            BLOCK_E=BLOCK_E,
        )
        return out
