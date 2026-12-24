import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_mean_kernel(
    x_ptr,            # (batch_size, seq_length) int64 indices
    w_ptr,            # (num_embeddings, embedding_dim) fp32 weight
    out_ptr,          # (batch_size, embedding_dim) fp32 out
    seq_length,
    embedding_dim,
    n_dblocks,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    # sequence offsets (padded to BLOCK_S, mask to seq_length)
    s_off = tl.arange(0, BLOCK_S)
    s_mask = s_off < seq_length

    # dimension tile offsets for this program
    d_start = pid_d * BLOCK_D
    d_off = d_start + tl.arange(0, BLOCK_D)
    d_mask = d_off < embedding_dim

    # load indices for this batch row: shape (BLOCK_S,)
    idx = tl.load(x_ptr + pid_b * seq_length + s_off, mask=s_mask, other=0)

    # build 2D gather addresses: (BLOCK_S, BLOCK_D)
    # addr[s, d] = w_ptr + idx[s] * embedding_dim + d_off[d]
    idx_col = idx[:, None]                       # (BLOCK_S, 1)
    d_row = d_off[None, :]                       # (1, BLOCK_D)
    offsets = idx_col * embedding_dim + d_row    # (BLOCK_S, BLOCK_D)

    full_mask = (s_mask[:, None]) & (d_mask[None, :])
    vals = tl.load(w_ptr + offsets, mask=full_mask, other=0.0)  # (BLOCK_S, BLOCK_D)

    # sum over sequence axis, divide by actual seq_length
    summed = tl.sum(vals, 0)                     # (BLOCK_D,)
    result = summed / seq_length

    out_off = pid_b * embedding_dim + d_off
    tl.store(out_ptr + out_off, result, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x):
        weight = self.embedding.weight
        seq_length = x.shape[1]
        embedding_dim = self.embedding_dim

        x_int = x.contiguous()
        w_cont = weight.contiguous()

        batch_size = x_int.shape[0]
        out = torch.empty((batch_size, embedding_dim), device=x.device, dtype=w_cont.dtype)

        # choose block sizes
        BLOCK_D = 128
        n_dblocks = triton.cdiv(embedding_dim, BLOCK_D)
        BLOCK_S = triton.next_power_of_2(seq_length)
        # cap BLOCK_S reasonably; if seq_length huge loop handled below via masking only
        # (seq_length here is modest; keep single-tile over S)

        grid = (batch_size, n_dblocks)
        _emb_mean_kernel[grid](
            x_int, w_cont, out,
            seq_length, embedding_dim, n_dblocks,
            BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
        )
        return out
