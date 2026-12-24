import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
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

    # |x| without tl.abs (which mis-compiles on this Ascend backend):
    # x * sign(x) with sign in {-1, +1}; negative values are negated,
    # non-negative values are kept.
    sign = tl.where(vals < 0, -1.0, 1.0)
    vals = vals * sign

    dst = out_ptr + e * embedding_dim + offs_d
    tl.store(dst, vals, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.reshape(-1)
        weight = self.embedding.weight
        out = torch.empty(
            (x.numel(), self.embedding_dim),
            dtype=weight.dtype,
            device=weight.device,
        )
        BLOCK_E = 8
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        grid = (triton.cdiv(x.numel(), BLOCK_E),)
        _embedding_abs_kernel[grid](
            weight,
            x,
            out,
            self.embedding_dim,
            BLOCK_E=BLOCK_E,
            BLOCK_D=BLOCK_D,
        )
        return out
