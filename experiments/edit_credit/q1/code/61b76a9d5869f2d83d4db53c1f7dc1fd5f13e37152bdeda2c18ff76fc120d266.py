import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1, x2, out,
                    in_cols,
                    pad_left, pad_right,
                    pad_top, pad_bottom,
                    BLOCK: tl.constexpr):
    # x1, x2 are (batch, in_cols) contiguous rows of the original (batch,1,in_cols).
    # After F.pad with (left,right,top,bottom):
    #   last dim: in_cols + pad_left + pad_right  (padded_len)
    #   middle dim: 1 + pad_top + pad_bottom      (rows)
    # The extra middle-dim rows are all zeros.
    # cosine over dim=1 (the middle dim of size `rows`), for each padded column.
    # Only row index 0 (offset by pad_top) holds real data; other rows are 0.
    # So for each column c:
    #   sum over middle dim of a[m]*b[m] = a[0]*b[0]  (others zero)
    #   sum a^2 = a[0]^2 ; sum b^2 = b[0]^2
    # where a[0],b[0] are the padded values at column c (0 outside [pad_left, pad_left+in_cols)).
    # Result per column = (a0*b0) / (|a0| * |b0|) = sign, unless a0 or b0 is 0 -> 0.
    # Actually cosine = a0*b0 / (sqrt(a0^2)*sqrt(b0^2)) = a0*b0/(|a0||b0|).
    # If a0==0 or b0==0 -> denom 0 -> reference gives 0 (0/0 handled as 0 by F? -> nan)
    # But golden shows 0.0 at padded positions, so treat denom 0 -> 0.
    row = tl.program_id(0)
    padded_len = in_cols + pad_left + pad_right
    start = 0
    while start < padded_len:
        col = start + tl.arange(0, BLOCK)
        mask = col < padded_len
        in_col = col - pad_left
        in_mask = mask & (in_col >= 0) & (in_col < in_cols)
        a0 = tl.load(x1 + row * in_cols + in_col, mask=in_mask, other=0.0)
        b0 = tl.load(x2 + row * in_cols + in_col, mask=in_mask, other=0.0)
        dot = a0 * b0
        na = tl.abs(a0)
        nb = tl.abs(b0)
        denom = na * nb
        denom = tl.maximum(denom, 1e-12)
        # where denom was clamped (a0 or b0 == 0), result should be 0
        res = tl.where(denom > 1e-12, dot / (na * nb), 0.0)
        tl.store(out + row * padded_len + col, res, mask=mask)
        start += BLOCK


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # pad = (left, right, top, bottom) applied to last two dims
        pad_left, pad_right, pad_top, pad_bottom = self.pad
        # x shape: (batch, 1, sequence_length)
        x1 = x1.reshape(self.batch_size, self.sequence_length)
        x2 = x2.reshape(self.batch_size, self.sequence_length)
        padded_len = self.sequence_length + pad_left + pad_right
        out = torch.empty(self.batch_size, padded_len, dtype=torch.float32, device=x1.device)
        BLOCK = 128
        _cosine_kernel[(self.batch_size,)](
            x1, x2, out,
            self.sequence_length,
            pad_left, pad_right,
            pad_top, pad_bottom,
            BLOCK=BLOCK,
        )
        return out.reshape(self.batch_size, 1, padded_len)
