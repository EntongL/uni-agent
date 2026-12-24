import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    IDX,
    W,
    OUT,
    n_idx,
    n_cols,
    BLOCK: tl.constexpr,
):
    # F.embedding(x, weight) == weight.index_select(0, x).flatten()
    # IDX:  x flattened to 1D, shape (n_idx,)
    # W:    (num_embeddings, embedding_dim)
    # OUT:  (n_idx * embedding_dim,) flattened
    # One program handles a contiguous tile of flattened output elements; loop
    # tiles with a fixed grid of programs.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = n_idx * n_cols
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        r = offs // n_cols
        d = offs % n_cols
        idx = tl.load(IDX + r, mask=mask, other=0)
        vals = tl.load(W + idx * n_cols + d, mask=mask, other=0.0)
        tl.store(OUT + offs, vals, mask=mask)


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
        idx = x.reshape(-1).contiguous()
        n_idx = idx.shape[0]
        n_cols = weight.shape[1]
        dev = idx.device
        out = torch.empty((n_idx * n_cols,), device=dev, dtype=weight.dtype)
        if n_idx == 0:
            return out
        BLOCK = 256
        grid = (256,)
        _embedding_kernel[grid](idx, weight, out, n_idx, n_cols, BLOCK=BLOCK)
        return out
