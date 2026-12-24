import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1, x2, out,
                    in_rows, in_cols,
                    pad_left, pad_right,
                    BLOCK: tl.constexpr):
    # Each program handles one output row.
    row = tl.program_id(0)
    # Padded length: in_cols + pad_left + pad_right
    padded_len = in_cols + pad_left + pad_right
    # padded column index -> input column index
    # For a given padded column c:
    #   if c < pad_left: zero (left pad)
    #   elif c < pad_left + in_cols: input column (c - pad_left)
    #   else: zero (right pad)
    start = 0
    dot_acc = tl.zeros([BLOCK], dtype=tl.float32)
    n1_acc = tl.zeros([BLOCK], dtype=tl.float32)
    n2_acc = tl.zeros([BLOCK], dtype=tl.float32)
    while start < padded_len:
        col = start + tl.arange(0, BLOCK)
        mask = col < padded_len
        # map to input column
        in_col = col - pad_left
        in_mask = mask & (in_col >= 0) & (in_col < in_cols)
        # load
        v1 = tl.load(x1 + row * in_cols + in_col, mask=in_mask, other=0.0)
        v2 = tl.load(x2 + row * in_cols + in_col, mask=in_mask, other=0.0)
        dot_acc += v1 * v2
        n1_acc += v1 * v1
        n2_acc += v2 * v2
        start += BLOCK
    dot = tl.sum(dot_acc)
    n1 = tl.sum(n1_acc)
    n2 = tl.sum(n2_acc)
    denom = tl.sqrt(n1) * tl.sqrt(n2)
    denom = tl.maximum(denom, 1e-12)
    result = dot / denom
    tl.store(out + row, result)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # pad = (left, right, top, bottom) for 2D data
        pad_left, pad_right, pad_top, pad_bottom = self.pad
        # x shape: (batch, 1, sequence_length)
        x1 = x1.reshape(self.batch_size, self.sequence_length)
        x2 = x2.reshape(self.batch_size, self.sequence_length)
        out = torch.empty(self.batch_size, dtype=torch.float32, device=x1.device)
        BLOCK = 128
        _cosine_kernel[(self.batch_size,)](
            x1, x2, out,
            self.batch_size, self.sequence_length,
            pad_left, pad_right,
            BLOCK=BLOCK,
        )
        return out.reshape(self.batch_size, 1)
