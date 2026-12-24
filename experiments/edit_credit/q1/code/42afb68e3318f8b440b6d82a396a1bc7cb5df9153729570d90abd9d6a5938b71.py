import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    n_rows,
    num_embeddings,
    embedding_dim,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    idx = tl.load(idx_ptr + row)
    idx = tl.minimum(idx, num_embeddings - 1)
    offs = tl.arange(0, BLOCK)
    mask = offs < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + offs, mask=mask)
    tl.store(out_ptr + row * embedding_dim + offs, vals, mask=mask)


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
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding_dict["embedding"].weight
        x = x.contiguous()
        n_rows = x.numel()
        embedding_dim = self._embedding_dim
        out = torch.empty((n_rows, embedding_dim), dtype=weight.dtype, device=weight.device)
        BLOCK = triton.next_power_of_2(embedding_dim)
        grid = (n_rows,)
        _embedding_kernel[grid](
            x,
            weight,
            out,
            n_rows,
            self._num_embeddings,
            embedding_dim,
            BLOCK=BLOCK,
        )
        return out
