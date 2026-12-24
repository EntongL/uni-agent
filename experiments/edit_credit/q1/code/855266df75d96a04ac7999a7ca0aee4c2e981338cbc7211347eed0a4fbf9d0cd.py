import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_embedding_kernel(
    x_ptr, weight_ptr, out_ptr,
    batch_size, seq_len, embedding_dim,
    BLOCK_B: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_E: tl.constexpr,
):
    # 2D grid: (batch_blocks, seq_blocks)
    b_start = tl.program_id(0) * BLOCK_B
    s_start = tl.program_id(1) * BLOCK_S

    b_off = tl.arange(0, BLOCK_B)
    s_off = tl.arange(0, BLOCK_S)
    e_off = tl.arange(0, BLOCK_E)

    b_mask = b_start + b_off < batch_size
    s_mask = s_start + s_off < seq_len
    e_mask = e_off < embedding_dim

    # load indices: shape (BLOCK_B, BLOCK_S)
    row_idx = b_start + b_off  # [BLOCK_B]
    col_idx = s_start + s_off  # [BLOCK_S]
    idx = tl.load(x_ptr + row_idx[:, None] * seq_len + col_idx[None, :],
                  mask=b_mask[:, None] & s_mask[None, :], other=0)
    idx = idx.to(tl.int32)

    # triu: keep where row <= col
    idx = tl.where(row_idx[:, None] <= col_idx[None, :], idx, 0)

    # embedding lookup: for each (b, s) pair, load weight[idx[b,s], :]
    # result shape: (BLOCK_B, BLOCK_S, BLOCK_E)
    vals = tl.load(weight_ptr + idx[:, :, None] * embedding_dim + e_off[None, None, :],
                   mask=(b_mask[:, None] & s_mask[None, :])[:, :, None] & e_mask[None, None, :],
                   other=0)

    # store
    out_ptr_idx = row_idx[:, None, None] * seq_len * embedding_dim + col_idx[None, :, None] * embedding_dim + e_off[None, None, :]
    tl.store(out_ptr + out_ptr_idx, vals,
             mask=(b_mask[:, None] & s_mask[None, :])[:, :, None] & e_mask[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embedding_dim, padding_idx=padding_idx)
        self._embedding_dim = embedding_dim

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.contiguous()
        batch_size, seq_len = x.shape
        out = torch.empty((batch_size, seq_len, self._embedding_dim), dtype=self.embedding.weight.dtype, device=x.device)
        BLOCK_B = 16
        BLOCK_S = 16
        BLOCK_E = triton.next_power_of_2(self._embedding_dim)
        grid = (triton.cdiv(batch_size, BLOCK_B), triton.cdiv(seq_len, BLOCK_S))
        _triu_embedding_kernel[grid](x, self.embedding.weight, out, batch_size, seq_len, self._embedding_dim,
                                     BLOCK_B=BLOCK_B, BLOCK_S=BLOCK_S, BLOCK_E=BLOCK_E)
        return out
