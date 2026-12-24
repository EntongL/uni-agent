import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    weight_ptr,
    index_ptr,
    out_ptr,
    num_indices,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * 256 + tl.arange(0, 256)
    row_mask = row < num_indices
    for d in tl.range(0, embedding_dim, BLOCK_D):
        cols = d + tl.arange(0, BLOCK_D)
        col_mask = cols < embedding_dim
        idx = tl.load(index_ptr + row, mask=row_mask, other=0)
        vals = tl.load(weight_ptr + idx[:, None] * embedding_dim + cols[None, :],
                       mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        tl.store(out_ptr + row[:, None] * embedding_dim + cols[None, :],
                 vals, mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, max_norm,
                 norm_type, scale_grad_by_freq, sparse):
        super().__init__()
        self.embedding_dict = nn.ModuleDict(
            {
                "embedding": nn.Embedding(
                    num_embeddings,
                    embedding_dim,
                    padding_idx=padding_idx,
                    max_norm=max_norm,
                    norm_type=norm_type,
                    scale_grad_by_freq=scale_grad_by_freq,
                    sparse=sparse,
                )
            }
        )

    def forward(self, x):
        weight = self.embedding_dict["embedding"].weight
        num_indices = x.shape[0]
        embedding_dim = weight.shape[1]
        out = torch.empty((num_indices, embedding_dim), dtype=weight.dtype,
                          device=weight.device)
        grid = (triton.cdiv(num_indices, 256),)
        _embedding_kernel[grid](
            weight,
            x,
            out,
            num_indices,
            embedding_dim,
            BLOCK_D=32,
            num_warps=4,
        )
        return out
