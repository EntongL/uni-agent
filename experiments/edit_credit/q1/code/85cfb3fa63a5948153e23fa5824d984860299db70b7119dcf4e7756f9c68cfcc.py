import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(
    x1_ptr, x2_ptr, out_ptr,
    seq_len, out_len,
    left, right, top, bottom,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # padded output length along last dim
    acc_num = tl.zeros([BLOCK], dtype=tl.float32)
    acc_x1sq = tl.zeros([BLOCK], dtype=tl.float32)
    acc_x2sq = tl.zeros([BLOCK], dtype=tl.float32)

    for start in range(0, out_len, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < out_len
        # map padded col back to original col
        orig_col = cols - left
        in_mask = mask & (orig_col >= 0) & (orig_col < seq_len)
        # x1 shape: (batch, 1, seq_len); padded along dim 0 (top) and dim 2 (left/right)
        # top padding is on dim 0 (batch). row index in padded batch space.
        # top adds to front of dim0, bottom to end.
        # So padded row r corresponds to original row r - top if 0 <= r-top < batch.
        # But we only compute for valid output rows (handled by grid). Here row is original batch idx.
        x1 = tl.load(x1_ptr + row * seq_len + orig_col, mask=in_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x2_ptr + row * seq_len + orig_col, mask=in_mask, other=0.0).to(tl.float32)
        acc_num += x1 * x2
        acc_x1sq += x1 * x1
        acc_x2sq += x2 * x2

    num = tl.sum(acc_num, axis=0)
    denom = tl.sqrt(tl.sum(acc_x1sq, axis=0) * tl.sum(acc_x2sq, axis=0))
    denom = tl.maximum(denom, 1e-12)
    sim = num / denom
    tl.store(out_ptr + row, sim)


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
        out = torch.empty(batch, device=x1.device, dtype=torch.float32)
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        BLOCK = 128
        grid = (batch,)
        _pad_cosine_kernel[grid](
            x1c, x2c, out,
            seq_len, out_len,
            left, right, top, bottom,
            BLOCK=BLOCK,
        )
        return out
