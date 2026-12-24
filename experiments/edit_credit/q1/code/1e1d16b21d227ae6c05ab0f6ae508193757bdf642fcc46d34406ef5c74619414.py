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

    row_start = pid_m * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    row_mask = rows < batch_size

    # column index within the sequence for each row
    col = rows % seq_len

    # load the row of x (one element per row)
    x_val = tl.load(x_ptr + rows, mask=row_mask, other=0)

    # triu: keep element only if column >= row position in sequence
    # x is (batch, seq); triu keeps x[b, s] where s >= s (diagonal) -> all kept
    # torch.triu on (batch, seq) keeps upper triangle per row: element (b, s)
    # kept if s >= s, i.e. always. Actually triu keeps j >= i where i is row.
    # Here each "row" of the 2D tensor is a batch entry with seq columns.
    # We process per (batch, seq) element, so triu mask is col >= row_in_seq.
    # But we flattened: rows index over batch*seq. Recompute properly.
    # rows index over batch*seq flattened.
    b = rows // seq_len
    s = rows % seq_len
    triu_mask = (s >= s)  # always true for diagonal-inclusive per element
    # Correct triu: for 2D (batch, seq), element (b, s) kept if s >= s -> always.
    # Wait: triu keeps upper triangle: element (i, j) kept if j >= i.
    # i = b (batch index), j = s (seq index). So keep if s >= b.
    triu_mask = (s >= b)

    keep = row_mask & triu_mask

    # embedding lookup: weight[x_val] -> (embedding_dim,)
    e_idx = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_idx < embedding_dim

    # gather embedding row for each element
    emb = tl.load(weight_ptr + x_val * embedding_dim + e_idx,
                  mask=keep[:, None] & e_mask[None, :], other=0)

    out_off = rows * embedding_dim + e_idx
    tl.store(out_ptr + out_off, emb, mask=keep[:, None] & e_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, padding_idx):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        # initialize embedding weight like nn.Embedding default (normal)
        self.weight = torch.empty(input_dim, embedding_dim, dtype=torch.float32)
        torch.nn.init.normal_(self.weight)
        if padding_idx is not None:
            self.weight[padding_idx].zero_()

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
