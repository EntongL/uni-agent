import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator:
#   x -> nn.Embedding(num_embeddings, embedding_dim)(x)   # gather rows
#       -> nn.SyncBatchNorm(embedding_dim)(emb)           # batch-normalise
# Input x is a 1-D index tensor of shape (N,).  The embedding produces (N, C).
# SyncBatchNorm (single device, training mode) is numerically identical to
# BatchNorm2d with the batch dimension treated as N: per-channel mean/var over
# the N gathered rows, then affine scale/shift.  Output stays (N, C).
# ---------------------------------------------------------------------------


@triton.jit
def _embed_bn_kernel(
    x_ptr,          # int64 indices, shape (N,)
    w_ptr,          # embedding weight (num_embeddings, C)
    bn_w_ptr,       # bn weight (C,)
    bn_b_ptr,       # bn bias (C,)
    out_ptr,        # (N, C)
    N,
    C,
    eps,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)          # one program per input row
    idx = tl.load(x_ptr + row)      # embedding index for this row

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    # gather this row from the embedding table
    x_row = tl.load(w_ptr + idx * C + offs_c, mask=c_mask, other=0.0)

    # channel-wise mean/var over the whole batch (N rows).  Each row-program
    # re-gathers every row and reduces along the batch axis.  N is small here
    # (16) so this stays cheap and exact.
    sum_acc = tl.zeros((BLOCK_C,), dtype=x_row.dtype)
    sq_acc = tl.zeros((BLOCK_C,), dtype=x_row.dtype)
    for r in range(N):
        ir = tl.load(x_ptr + r)
        xr = tl.load(w_ptr + ir * C + offs_c, mask=c_mask, other=0.0)
        sum_acc += xr
        sq_acc += xr * xr

    mean = sum_acc / N
    # PyTorch normalises with the biased (population) variance in the forward
    # pass; the unbiased N/(N-1) correction is applied only to running_var.
    var = sq_acc / N - mean * mean

    inv_std = 1.0 / tl.sqrt(var + eps)

    scale = tl.load(bn_w_ptr + offs_c, mask=c_mask, other=0.0)
    shift = tl.load(bn_b_ptr + offs_c, mask=c_mask, other=0.0)

    y = (x_row - mean) * inv_std * scale + shift
    tl.store(out_ptr + row * C + offs_c, y, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        C = self.embedding.embedding_dim

        out = torch.empty((N, C), device=x.device, dtype=self.embedding.weight.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        _embed_bn_kernel[(N,)](
            x,
            self.embedding.weight,
            self.sync_batch_norm.weight,
            self.sync_batch_norm.bias,
            out,
            N,
            C,
            self.sync_batch_norm.eps,
            BLOCK_C=BLOCK_C,
        )
        return out
