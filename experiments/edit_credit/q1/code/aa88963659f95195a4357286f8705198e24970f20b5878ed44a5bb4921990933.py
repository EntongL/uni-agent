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
    # OUT: (n_rows, n_cols, embedding_dim)
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if pid >= n_rows:
        return
    mask = cols < n_cols
    idx = tl.load(IDX + pid.to(tl.int64) * n_cols + cols, mask=mask, other=0)
    src = W + idx.to(tl.int64)[:, None] * n_cols + cols[None, :]
    vals = tl.load(src, mask=mask[:, None], other=0.0)
    dst = OUT + pid.to(tl.int64) * n_cols * BLOCK + cols[:, None] * n_cols + tl.arange(0, BLOCK)[None, :]
    tl.store(dst, vals, mask=mask[:, None])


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
        out = torch.empty((n_rows, n_cols, n_cols), device=dev, dtype=self.embedding_dict["embedding"].weight.dtype)
        if n_rows == 0:
            return out
        BLOCK = 256
        grid = (n_rows,)
        _embedding_kernel[grid](idx, self.embedding_dict["embedding"].weight, out, n_rows, n_cols, BLOCK=BLOCK)
        return out
