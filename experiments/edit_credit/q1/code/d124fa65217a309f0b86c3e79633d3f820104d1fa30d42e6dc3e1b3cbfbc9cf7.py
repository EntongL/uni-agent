import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(x1, x2, out, seq_len, left, right, top, bottom,
                        in_batch, in_ch,
                        out_rows, out_cols,
                        BLOCK: tl.constexpr):
    # Each program handles one output column j (in [0, out_cols)).
    # out shape: (out_rows, out_cols)
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    row_mask = rows < out_rows
    # input row index for this padded row
    i = rows - top
    in_row_valid = (i >= 0) & (i < in_batch * in_ch)
    # input col index for this padded col
    col = j - left
    in_col_valid = (col >= 0) & (col < seq_len)
    valid = row_mask & in_row_valid & in_col_valid
    v1 = tl.load(x1 + i * seq_len + col, mask=valid, other=0.0)
    v2 = tl.load(x2 + i * seq_len + col, mask=valid, other=0.0)
    dot = tl.sum(v1 * v2, axis=0)
    n1 = tl.sqrt(tl.sum(v1 * v1, axis=0))
    n2 = tl.sqrt(tl.sum(v2 * v2, axis=0))
    denom = n1 * n2
    result = tl.where(denom > 0, dot / denom, 0.0)
    tl.store(out + j, result)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        left, right, top, bottom = self.pad
        shape = x1.shape  # (batch, ch, seq)
        seq_len = shape[-1]
        in_batch = shape[0]
        in_ch = shape[1]
        out_rows = in_batch + top + bottom
        out_cols = seq_len + left + right
        out = torch.empty(out_rows, out_cols, dtype=x1.dtype, device=x1.device)
        BLOCK = triton.next_power_of_2(out_rows)
        _pad_cosine_kernel[(out_cols,)](
            x1, x2, out, seq_len, left, right, top, bottom,
            in_batch, in_ch, out_rows, out_cols,
            BLOCK=BLOCK,
        )
        return out
