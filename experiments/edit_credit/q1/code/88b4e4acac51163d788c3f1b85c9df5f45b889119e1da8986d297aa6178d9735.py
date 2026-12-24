import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    IDX,
    W,
    OUT,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
):
    # F.embedding(x, weight) == weight.index_select(0, x).flatten()
    # IDX: flattened index tensor of shape (n_rows, n_cols)
    # W:   (num_embeddings, embedding_dim)
    # OUT: (n_rows * n_cols, embedding_dim) flattened
    # One program handles a contiguous tile of flattened elements; loop tiles
    # with a fixed grid of programs.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = n_rows * n_cols * n_cols
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        r = offs // (n_cols * n_cols)
        rem = offs % (n_cols * n_cols)
        c = rem // n_cols
        d = rem % n_cols
        idx = tl.load(IDX + r * n_cols + c, mask=mask, other=0)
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
        idx = x.reshape(-1).contiguous()
        n_rows = idx.shape[0]
        n_cols = self.embedding_dict["embedding"].embedding_dim
        dev = idx.device
        out = torch.empty((n_rows * n_cols, n_cols), device=dev, dtype=self.embedding_dict["embedding"].weight.dtype)
        if n_rows == 0:
            return out
        BLOCK = 256
        grid = (256,)
        _embedding_kernel[grid](idx, self.embedding_dict["embedding"].weight, out, n_rows, n_cols, BLOCK=BLOCK)
        return out
