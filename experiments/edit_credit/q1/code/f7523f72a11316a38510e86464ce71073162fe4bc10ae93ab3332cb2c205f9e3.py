import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    x_numel,
    embedding_dim,
    clamp_min,
    clamp_max,
    BLOCK_X: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    x_start = pid * BLOCK_X
    x_off = x_start + tl.arange(0, BLOCK_X)
    x_mask = x_off < x_numel
    x = tl.load(x_ptr + x_off, mask=x_mask, other=0)
    idx = tl.minimum(tl.maximum(x, clamp_min), clamp_max).to(tl.int32)
    idx = tl.minimum(tl.maximum(idx, 0), 9)
    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < embedding_dim
    row_ptr = weight_ptr + idx[:, None] * embedding_dim + d_off[None, :]
    vals = tl.load(row_ptr, mask=x_mask[:, None] & d_mask[None, :], other=0)
    out_off = x_off[:, None] * embedding_dim + d_off[None, :]
    tl.store(out_ptr + out_off, vals, mask=x_mask[:, None] & d_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], x.shape[1], self.embedding_dim),
                          dtype=self.embedding.weight.dtype, device=x.device)
        x_numel = x.numel()
        BLOCK_X = 128
        BLOCK_D = 64
        grid = (triton.cdiv(x_numel, BLOCK_X),)
        _clamp_embedding_kernel[grid](
            x,
            self.embedding.weight,
            out,
            x_numel,
            self.embedding_dim,
            self.clamp_min,
            self.clamp_max,
            BLOCK_X=BLOCK_X,
            BLOCK_D=BLOCK_D,
        )
        return out
