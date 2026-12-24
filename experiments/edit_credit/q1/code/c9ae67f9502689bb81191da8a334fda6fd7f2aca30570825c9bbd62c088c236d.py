import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_embedding_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    batch_size,
    seq_len,
    embedding_dim,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_e = tl.program_id(1)

    total = batch_size * seq_len
    row_start = pid_m * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    row_mask = rows < total

    # load x values (flattened batch*seq)
    x_val = tl.load(x_ptr + rows, mask=row_mask, other=0)

    # triu: for 2D (batch, seq), element (b, s) kept if s >= b, else 0
    b = rows // seq_len
    s = rows % seq_len
    triu_mask = (s >= b)
    x_val = tl.where(triu_mask & row_mask, x_val, 0)

    # embedding lookup
    e_idx = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_idx < embedding_dim

    # 2D gather: (BLOCK_M, BLOCK_E)
    offsets = x_val[:, None] * embedding_dim + e_idx[None, :]
    mask = row_mask[:, None] & e_mask[None, :]
    emb = tl.load(weight_ptr + offsets, mask=mask, other=0)

    out_off = rows[:, None] * embedding_dim + e_idx[None, :]
    tl.store(out_ptr + out_off, emb, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, padding_idx):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        w = torch.empty(input_dim, embedding_dim, dtype=torch.float32)
        torch.nn.init.normal_(w)
        if padding_idx is not None:
            w[padding_idx].zero_()
        self.register_buffer("weight", w)

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len = x.shape
        embedding_dim = self.embedding_dim
        out = torch.empty(batch_size, seq_len, embedding_dim,
                          dtype=self.weight.dtype, device=x.device)

        total = batch_size * seq_len
        BLOCK_M = 128
        BLOCK_E = 64
        grid = (triton.cdiv(total, BLOCK_M), triton.cdiv(embedding_dim, BLOCK_E))
        _triu_embedding_kernel[grid](
            x, self.weight, out,
            batch_size, seq_len, embedding_dim,
            BLOCK_M=BLOCK_M, BLOCK_E=BLOCK_E,
        )
        return out
