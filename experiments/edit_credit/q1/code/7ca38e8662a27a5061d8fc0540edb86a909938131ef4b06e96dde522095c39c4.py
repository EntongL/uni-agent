import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator, faithfully:
#     x = self.embedding(x)                          # [B, S, D]
#     out[b, k, d] = x[b, indices[b, k], d]          # gather over the sequence dim
# The nn.Embedding lookup (the reference's op1) runs first; the sequence-dim gather
# (the reference's op2) is realised by a real Triton kernel that reads the
# contiguous [B, S, D] embedding tensor directly, reproducing torch.gather(dim=1).


@triton.jit
def _gather1_kernel(
    x_ptr,      # [B, S, D] float32 contiguous = self.embedding(x)
    idx_ptr,    # [B, K] int64 positions in [0, S)
    out_ptr,    # [B, K, D] float32
    S, K, D,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    k = tl.program_id(1)
    ipos = tl.load(idx_ptr + b * K + k)
    srow = x_ptr + (b * S + ipos) * D
    orow = out_ptr + (b * K + k) * D
    for off in tl.range(0, D, BLOCK_D):
        d = off + tl.arange(0, BLOCK_D)
        m = d < D
        v = tl.load(srow + d, mask=m)
        tl.store(orow + d, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        # op1: nn.Embedding lookup (reference expression), contiguous [B, S, D]
        x = self.embedding(x)
        if not x.is_contiguous():
            x = x.contiguous()
        B, S, D = x.shape
        K = self.index_dim
        out = torch.empty((B, K, D), device=x.device, dtype=x.dtype)
        # op2: sequence-dim gather via real Triton kernel (reference semantics)
        idx64 = indices.to(torch.int64)
        if not idx64.is_contiguous():
            idx64 = idx64.contiguous()
        BLOCK_D = 64
        _gather1_kernel[(B, K)](x, idx64, out, S, K, D, BLOCK_D=BLOCK_D)
        return out
