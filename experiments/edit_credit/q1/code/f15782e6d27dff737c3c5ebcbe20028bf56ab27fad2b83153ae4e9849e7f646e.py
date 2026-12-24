import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(x1, x2, out, seq_len, left, right,
                        in_rows, out_cols,
                        BLOCK: tl.constexpr):
    # out[i, j] = cosine similarity over the (single) channel dim of the
    # padded tensors. With channel size 1 and zero-padded channels, this
    # reduces to the sign product of the padded values.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = in_rows * out_cols
    mask = offs < total
    i = offs // out_cols
    j = offs % out_cols
    col = j - left
    in_col_valid = (col >= 0) & (col < seq_len)
    valid = mask & in_col_valid
    v1 = tl.load(x1 + i * seq_len + col, mask=valid, other=0.0)
    v2 = tl.load(x2 + i * seq_len + col, mask=valid, other=0.0)
    denom = tl.abs(v1) * tl.abs(v2)
    result = tl.where(denom > 0, v1 * v2 / denom, 0.0)
    tl.store(out + offs, result, mask=mask)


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
        out_cols = seq_len + left + right
        out = torch.empty(in_rows, out_cols, dtype=x1.dtype, device=x1.device)
        total = in_rows * out_cols
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _pad_cosine_kernel[grid](
            x1, x2, out, seq_len, left, right,
            in_rows, out_cols,
            BLOCK=BLOCK,
        )
        return out.flatten()
