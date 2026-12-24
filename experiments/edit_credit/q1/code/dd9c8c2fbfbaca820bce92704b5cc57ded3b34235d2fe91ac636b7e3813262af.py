import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
# Triton kernels: embedding gather + sigmoid.  Real tl.load / tl.store.
#   x:   int32 [B, S]
#   W:   fp32 [N, D]   row-major embedding table
#   out: fp32 [B, S, D]
# out[b,s,d] = sigmoid( W[x[b,s], d] )
# =====================================================================

# General path.  grid=(rows,): program r owns exactly one flattened row and
# loops over the dim columns in 32-wide tiles (dim<=512 here).
@triton.jit
def _emb_sig_row(
    W,             # fp32 [N, D]
    x_flat,        # int32 [rows]
    out,           # fp32 [rows, D]
    dim,           # i32
    BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0)
    e = tl.load(x_flat + r)
    for i in range(0, dim, BLOCK_C):
        c = i + tl.arange(0, BLOCK_C)
        wp = W + e * dim + c
        op = out + r * dim + c
        tl.store(op, tl.sigmoid(tl.load(wp)))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        device = x.device
        B, S = x.shape
        W2 = self.embedding.weight.to(torch.float32).reshape(-1, self.embedding.weight.shape[1])
        D = W2.shape[1]
        rows = B * S

        xf = x.to(torch.int32).reshape(rows).contiguous()
        out_rows = torch.empty((rows, D), dtype=torch.float32, device=device)

        _emb_sig_row[(rows,)](W2, xf, out_rows, int(D), BLOCK_C=32)

        return out_rows.reshape(B, S, D)
