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
    idx = tl.load(x_ptr + (b_start + b_off) * seq_len + (s_start + s_off),
                  mask=b_mask[:, None] & s_mask[None, :], other=0)
    idx = idx.to(tl.int32)

    # triu: keep where global_col >= global_row
    global_row = b_start + b_off  # this is actually the batch index, not row
    # Wait, triu is on the 2D (batch, seq) tensor? No, triu is on the (seq, seq) part.
    # Actually x is (batch, seq), and torch.triu(x) treats it as a 2D matrix.
    # So triu keeps elements where row_idx <= col_idx in the (batch, seq) matrix.
    # row_idx = b_start + b_off, col_idx = s_start + s_off
    row_idx = b_start + b_off
    col_idx = s_start + s_off
    idx = tl.where(row_idx[:, None] <= col_idx[None, :], idx, 0)

    # embedding lookup: for each (b, s) pair, load weight[idx[b,s], :]
    # result shape: (BLOCK_B, BLOCK_S, BLOCK_E)
    vals = tl.load(weight_ptr + idx * embedding_dim + e_off[None, None, :],
                   mask=(b_mask[:, None] & s_mask[None, :])[:, :, None] & e_mask[None, None, :],
                   other=0)

    # store
    out_idx = (b_start + b_off) * seq_len * embedding_dim + (s_start + s_off) * embedding_dim + e_off
    tl.store(out_ptr + out_idx, vals,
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
