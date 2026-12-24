import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    num_tokens,
    embedding_dim,
    BLOCK_N: tl.constexpr,
):
    # One program per token row.
    row = tl.program_id(0)
    if row >= num_tokens:
        return
    idx = tl.load(x_ptr + row)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse):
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
        num_tokens = x.shape[0]
        embedding_dim = weight.shape[1]
        out = torch.empty((num_tokens, embedding_dim), device=weight.device, dtype=weight.dtype)
        BLOCK_N = triton.next_power_of_2(embedding_dim)
        _embedding_gather_kernel[(num_tokens,)](
            x,
            weight,
            out,
            num_tokens,
            embedding_dim,
            BLOCK_N=BLOCK_N,
        )
        return out
