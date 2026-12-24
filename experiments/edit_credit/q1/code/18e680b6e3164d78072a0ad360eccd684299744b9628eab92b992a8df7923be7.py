import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    table_ptr,
    x_ptr,
    indices_ptr,
    out_ptr,
    S,
    D,
    IDIM,
    BLOCK_IDIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)

    offs_id = tl.arange(0, BLOCK_IDIM)
    offs_d = tl.arange(0, BLOCK_D)

    idx_row = b * IDIM
    id_mask = offs_id < IDIM

    # token ids: x[b, S]
    x_row = x_ptr + b * S
    # index values: indices[b, IDIM]
    ind_row = indices_ptr + idx_row

    for i in tl.range(0, IDIM):
        # scalar index value for row i
        j = tl.load(ind_row + i)
        # scalar token id x[b, j]
        tok = tl.load(x_row + j)
        # gather table row tok, dim block offs_d
        src = table_ptr + tok * D + offs_d
        vals = tl.load(src)
        # store out[b, i, :]
        dst = out_ptr + ((b * IDIM + i) * D) + offs_d
        tl.store(dst, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        table = self.embedding.weight  # (N, D) contiguous fp32
        N, D = table.shape
        B, S = x.shape
        IDIM = indices.shape[1]
        out = torch.empty((B, IDIM, D), dtype=table.dtype, device=table.device)

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_IDIM = triton.next_power_of_2(IDIM)

        grid = (B,)
        _embedding_gather_kernel[grid](
            table, x, indices, out,
            S, D, IDIM,
            BLOCK_IDIM=BLOCK_IDIM,
            BLOCK_D=BLOCK_D,
        )
        return out
