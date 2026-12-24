import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_all_nonzero_kernel(idx_ptr, w_ptr, out_ptr, D,
                              BLOCK_D: tl.constexpr):
    # One program per query row.  Gathers the embedding row of the selected
    # index into [BLOCK_D] and checks that every REAL (in-bounds) column is
    # bitwise-nonzero, which is exactly torch.all(float_row, dim=-1) on fp16.
    row = tl.program_id(0)
    e = tl.load(idx_ptr + row).to(tl.int32)

    db = tl.arange(0, BLOCK_D)
    cmask = db < D
    # default=1.0 (nonzero) so padded cols can never trigger the zero test
    vals = tl.load(w_ptr + e * D + db, mask=cmask, other=1.0)
    bits = vals.to(tl.uint16, bitcast=True)
    is_zero = (bits == 0) & cmask
    all_nonzero = tl.sum(is_zero.to(tl.int32), axis=0) == 0
    tl.store(out_ptr + row, all_nonzero.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        dev = x.device
        D = self.embedding_dim
        B = x.shape[0]
        idx = x.reshape(-1).contiguous()
        w = self.weight.contiguous()
        out_i8 = torch.empty((B,), dtype=torch.int8, device=dev)

        BLOCK_D = max(1, triton.next_power_of_2(D))
        grid = (B,)
        _embed_all_nonzero_kernel[grid](idx, w, out_i8, D, BLOCK_D=BLOCK_D)
        return out_i8.view(torch.bool)
