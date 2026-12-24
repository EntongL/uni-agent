import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clamp_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    num_rows,
    embedding_dim,
    clamp_min,
    clamp_max,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, clamp_min), clamp_max)
    tl.store(out_ptr + row * embedding_dim + dim_offsets, vals, mask=mask)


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
            dtype=self.embedding.weight.dtype,
            device=x.device,
        )
        num_rows = x.shape[0]
        block_dim = triton.next_power_of_2(self.embedding_dim)
        _embedding_clamp_kernel[(num_rows,)](
            x,
            self.embedding.weight,
            out,
            num_rows,
            self.embedding_dim,
            self.clamp_min,
            self.clamp_max,
            BLOCK_DIM=block_dim,
        )
        return out
