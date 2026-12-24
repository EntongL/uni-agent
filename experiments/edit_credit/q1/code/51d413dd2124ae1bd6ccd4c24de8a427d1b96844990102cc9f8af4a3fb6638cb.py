import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_gather_kernel(
    w_ptr, x_ptr, ind_ptr, out_ptr,
    B, seq, I, D,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    rows = B * I
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    valid_m = offs_m < rows
    b = offs_m // I
    j = offs_m % I

    idx_in_seq = tl.load(ind_ptr + b * I + j, mask=valid_m, other=0)
    tok = tl.load(x_ptr + b * seq + idx_in_seq, mask=valid_m, other=0)

    offs_kb = tok[:, None] * D + offs_k[None, :]
    vals = tl.load(w_ptr + offs_kb, mask=valid_m[:, None], other=0.0)

    out_offs = offs_m[:, None] * D + offs_k[None, :]
    tl.store(out_ptr + out_offs, vals, mask=valid_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        w = self.embedding.weight
        B, seq = x.shape
        I = indices.shape[1]
        D = w.shape[1]
        out = torch.empty((B, I, D), device=w.device, dtype=w.dtype)

        rows = B * I
        # constexpr block sizes; BM covers all rows, BK covers D
        BM = max(1, triton.next_power_of_2(rows))
        BK = max(1, triton.next_power_of_2(D))
        grid_m = triton.cdiv(rows, BM)
        grid_k = triton.cdiv(D, BK)
        grid = (grid_m, grid_k)

        _emb_gather_kernel[grid](
            w, x, indices, out,
            B, seq, I, D,
            BM, BK,
        )
        return out
