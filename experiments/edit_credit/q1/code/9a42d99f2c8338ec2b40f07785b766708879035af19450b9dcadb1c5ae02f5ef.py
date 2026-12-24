import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(x1, x2, out, seq_len, left, right,
                        in_rows, ch, out_cols,
                        BLOCK: tl.constexpr):
    # Each program handles one output column j in [0, out_cols).
    # out shape: (in_rows, out_cols) flattened.
    # cosine over channel dim (dim=1) of the padded tensors.
    j = tl.program_id(0)
    col = j - left
    in_col_valid = (col >= 0) & (col < seq_len)
    rows = tl.arange(0, BLOCK)
    row_mask = rows < in_rows
    chs = tl.arange(0, BLOCK)
    ch_mask = chs < ch
    valid = row_mask[:, None] & ch_mask[None, :] & in_col_valid
    # x1 layout: (in_rows, ch, seq)
    v1 = tl.load(x1 + rows[:, None] * ch * seq_len
                 + chs[None, :] * seq_len + col,
                 mask=valid, other=0.0)
    v2 = tl.load(x2 + rows[:, None] * ch * seq_len
                 + chs[None, :] * seq_len + col,
                 mask=valid, other=0.0)
    dot = tl.sum(v1 * v2, axis=1)
    n1 = tl.sqrt(tl.sum(v1 * v1, axis=1))
    n2 = tl.sqrt(tl.sum(v2 * v2, axis=1))
    denom = n1 * n2
    result = tl.where(denom > 0, dot / denom, 0.0)
    tl.store(out + rows * out_cols + j, result, mask=row_mask)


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
        in_rows = shape[0]
        ch = shape[1]
        out_cols = seq_len + left + right
        out = torch.empty(in_rows, out_cols, dtype=x1.dtype, device=x1.device)
        BLOCK = triton.next_power_of_2(max(in_rows, ch))
        _pad_cosine_kernel[(out_cols,)](
            x1, x2, out, seq_len, left, right,
            in_rows, ch, out_cols,
            BLOCK=BLOCK,
        )
        return out.flatten()
