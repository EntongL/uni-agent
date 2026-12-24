import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clamp_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    clamp_min,
    clamp_max,
    num_rows,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < embedding_dim
    idx = tl.load(idx_ptr + row)
    base = idx.to(tl.int64) * embedding_dim
    vals = tl.load(weight_ptr + base + d, mask=mask)
    vals = tl.maximum(vals, clamp_min)
    vals = tl.minimum(vals, clamp_max)
    tl.store(out_ptr + row * embedding_dim + d, vals, mask=mask)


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
        weight = self.embedding.weight
        x = x.contiguous()
        num_rows = x.numel()
        embedding_dim = self.embedding_dim
        out = torch.empty(
            (num_rows, embedding_dim),
            dtype=weight.dtype,
            device=weight.device,
        )
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        _embedding_clamp_kernel[(num_rows,)](
            x,
            weight,
            out,
            self.clamp_min,
            self.clamp_max,
            num_rows,
            embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out
