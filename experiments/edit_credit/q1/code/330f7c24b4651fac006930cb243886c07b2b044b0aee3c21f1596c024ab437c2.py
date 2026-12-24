import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clamp_kernel(
    x_ptr, weight_ptr, out_ptr,
    num_rows, embedding_dim,
    clamp_min, clamp_max,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, clamp_min), clamp_max)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_embeddings,
        padding_idx,
        max_norm,
        norm_type,
        scale_grad_by_freq,
        sparse,
        clamp_min,
        clamp_max,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings,
            embedding_dim,
            padding_idx=padding_idx,
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
        )
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.embedding_dim),
            device=x.device,
            dtype=self.embedding.weight.dtype,
        )
        num_rows = x.shape[0]
        BLOCK_DIM = 128
        grid = (num_rows,)
        _embedding_clamp_kernel[grid](
            x, self.embedding.weight, out,
            num_rows, self.embedding_dim,
            self.clamp_min, self.clamp_max,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
