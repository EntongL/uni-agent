import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_all_kernel(
    x_ptr,          # (B,) int row indices
    w_ptr,          # (E, D) float weight (embedding table)
    out_ptr,        # (B,) bool output
    D,              # embedding_dim
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = tl.load(x_ptr + pid)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    # gather weight[row_idx, d]
    vals = tl.load(w_ptr + row_idx * D + offs, mask=mask, other=0.0)
    # torch.all on float: elementwise != 0.0, masked lanes True, AND reduce
    nz = (vals != 0.0) & mask
    res = tl.min(nz.to(tl.int8), axis=0).to(tl.int8).to(tl.bool)
    tl.store(out_ptr + pid, res)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.embed = F.embedding
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        B = x.shape[0]
        D = self.embedding_dim
        out = torch.empty((B,), device=x.device, dtype=torch.bool)
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _embed_all_kernel[(B,)](
            x, self.weight, out,
            D,
            BLOCK_D=BLOCK_D,
        )
        return out
