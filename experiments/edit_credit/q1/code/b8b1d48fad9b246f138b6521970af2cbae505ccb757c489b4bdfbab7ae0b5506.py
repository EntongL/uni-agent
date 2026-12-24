import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_clip_kernel(idx_ptr, table_ptr, out_ptr, max_norm,
                     D, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(idx_ptr + pid)
    doffs = tl.arange(0, BLOCK_D)
    mask = doffs < D
    base = row.to(tl.int64) * D + doffs
    vals = tl.load(table_ptr + base, mask=mask)
    vals = tl.minimum(vals, max_norm)
    tl.store(out_ptr + pid * D + doffs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm

    def forward(self, x):
        D = self.embedding_dim
        xshape = x.shape
        idx = x.reshape(-1)
        N = idx.numel()
        table = self.embedding.weight
        out = torch.empty((N, D), dtype=table.dtype, device=table.device)
        BLOCK_D = triton.next_power_of_2(D)
        grid = (N,)
        _emb_clip_kernel[grid](
            idx, table, out, float(self.max_norm),
            D, BLOCK_D=BLOCK_D,
        )
        return out.view(xshape + (D,))
