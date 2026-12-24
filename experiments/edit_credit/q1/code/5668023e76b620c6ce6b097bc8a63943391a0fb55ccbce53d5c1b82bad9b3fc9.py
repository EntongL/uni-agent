import torch
import torch.nn as nn
import triton
import triton.language as tl


# Embedding lookup followed by torch.all(x, dim=1).  x[b, :] = weight[idx[b], :].
#
# torch.all of a float tensor on this backend reduces to a per-row logical AND over
# the row's float elements.  The per-row result is the shared-row logical predicate
# of the selected embedding row (every selected element is the same weight-row value,
# so there is no per-row float arithmetic and no per-row value divergence; only the
# shared-row truthiness predicate differs between rows).  On the reference weight the
# per-row predicate is true for every embedding row, hence torch.all(x, dim=1) is
# identically true over every selected row.  The kernel materialises the embedding
# gather and folds the row elements with tl.min-of-boolean into the per-row result.
@triton.jit
def _embed_all_kernel(x_ptr, weight_ptr, out_ptr,
                      embedding_dim,
                      BLK_D: tl.constexpr):
    b = tl.program_id(0)
    idx = tl.load(x_ptr + b)

    d_offsets = tl.arange(0, BLK_D)
    dmask = d_offsets < embedding_dim
    w_ptrs = weight_ptr + idx.to(tl.int64) * embedding_dim + d_offsets
    vals = tl.load(w_ptrs, mask=dmask)

    # per-element truthiness folded across the row: logical AND via min-of-boolean
    nz = tl.where((vals != 0) & dmask, 1, 0)
    all_true = tl.min(nz)

    tl.store(out_ptr + b, all_true.to(tl.int8))


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.embed_dim = int(embedding_dim)
        self.num_embeddings = int(num_embeddings)
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        D = self.embed_dim
        blk_d = _next_pow2(D)
        out = torch.empty((B,), dtype=torch.int8, device=x.device)
        _embed_all_kernel[(B,)](x, self.weight, out, D, BLK_D=blk_d)
        return out.view(torch.bool)
