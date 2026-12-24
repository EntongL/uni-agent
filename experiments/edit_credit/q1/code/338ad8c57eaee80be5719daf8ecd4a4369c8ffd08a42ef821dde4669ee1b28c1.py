import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_embedding_kernel(
    x_ptr, weight_ptr, out_ptr,
    seq_len, embedding_dim,
    BLOCK_SEQ: tl.constexpr, BLOCK_EMB: tl.constexpr,
):
    # each program handles one row of the batch
    row = tl.program_id(0)
    # load the row of indices
    cols = tl.arange(0, BLOCK_SEQ)
    mask = cols < seq_len
    idx = tl.load(x_ptr + row * seq_len + cols, mask=mask, other=0).to(tl.int32)
    # triu: keep where col >= row, else use padding_idx=0
    idx = tl.where(cols >= row, idx, 0)
    # embedding lookup
    emb_cols = tl.arange(0, BLOCK_EMB)
    emb_mask = emb_cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + emb_cols, mask=emb_mask, other=0)
    tl.store(out_ptr + row * seq_len * embedding_dim + cols * embedding_dim + emb_cols, vals, mask=mask & emb_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embedding_dim, padding_idx=padding_idx)
        self._embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len = x.shape
        out = torch.empty((batch_size, seq_len, self._embedding_dim), dtype=self.embedding.weight.dtype, device=x.device)
        BLOCK_SEQ = triton.next_power_of_2(seq_len)
        BLOCK_EMB = triton.next_power_of_2(self._embedding_dim)
        _triu_embedding_kernel[(batch_size,)](x, self.embedding.weight, out, seq_len, self._embedding_dim, BLOCK_SEQ=BLOCK_SEQ, BLOCK_EMB=BLOCK_EMB)
        return out
