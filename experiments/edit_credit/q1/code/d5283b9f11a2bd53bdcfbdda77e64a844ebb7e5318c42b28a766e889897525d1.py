import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(
    x1_ptr, x2_ptr, out_ptr,
    batch, seq_len, out_len,
    left, right, top, bottom,
    BLOCK: tl.constexpr,
):
    # out is (batch + top + bottom, 1); cosine along last dim
    out_row = tl.program_id(0)
    # original batch row corresponding to this padded row
    orig_row = out_row - top
    valid_row = (orig_row >= 0) & (orig_row < batch)

    acc_num = tl.zeros([BLOCK], dtype=tl.float32)
    acc_x1sq = tl.zeros([BLOCK], dtype=tl.float32)
    acc_x2sq = tl.zeros([BLOCK], dtype=tl.float32)

    if valid_row:
        for start in range(0, out_len, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < out_len
            orig_col = cols - left
            in_mask = mask & (orig_col >= 0) & (orig_col < seq_len)
            x1 = tl.load(x1_ptr + orig_row * seq_len + orig_col, mask=in_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x2_ptr + orig_row * seq_len + orig_col, mask=in_mask, other=0.0).to(tl.float32)
            acc_num += x1 * x2
            acc_x1sq += x1 * x1
            acc_x2sq += x2 * x2

    num = tl.sum(acc_num, axis=0)
    denom = tl.sqrt(tl.sum(acc_x1sq, axis=0) * tl.sum(acc_x2sq, axis=0))
    denom = tl.maximum(denom, 1e-12)
    sim = tl.where(valid_row, num / denom, 0.0)
    tl.store(out_ptr + out_row, sim)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        left, right, top, bottom = self.pad
        seq_len = self.sequence_length
        out_len = seq_len + left + right
        batch = self.batch_size
        out_batch = batch + top + bottom
        out = torch.empty(out_batch, 1, device=x1.device, dtype=torch.float32)
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        BLOCK = 128
        grid = (out_batch,)
        _pad_cosine_kernel[grid](
            x1c, x2c, out,
            batch, seq_len, out_len,
            left, right, top, bottom,
            BLOCK=BLOCK,
        )
        return out
