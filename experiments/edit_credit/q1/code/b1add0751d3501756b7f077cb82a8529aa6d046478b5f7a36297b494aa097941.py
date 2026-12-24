import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr, seq_len, height, pad_left, pad_right,
                      total_out, BLOCK: tl.constexpr):
    # out has shape [2, batch, seq_len + pad_left + pad_right, height]
    # out[0] == out[1] == padded x
    # padded layout: [pad_left zeros] [x] [pad_right zeros] along seq dim
    pid = tl.program_id(0)
    # total elements in one padded copy: (seq_len + pad_left + pad_right) * height
    copy_len = (seq_len + pad_left + pad_right) * height
    # each program handles BLOCK contiguous elements of the first copy,
    # then mirrors to the second copy
    start = pid * BLOCK
    # loop over the whole first copy in tiles
    for base in range(start, copy_len, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < copy_len
        # map linear index in padded copy to source
        # padded index p in [0, seq_len+pad_left+pad_right)
        # within a row of `height` elements
        row = offs // height
        col = offs % height
        src_seq = row - pad_left
        valid = mask & (src_seq >= 0) & (src_seq < seq_len)
        # x shape [batch, seq_len, height]; batch dim: assume batch=1 per copy?
        # Actually x is [batch, seq_len, height]. The padded output is
        # [2, batch, seq_len+pl+pr, height]. We need batch handling.
        # Handle batch via outer loop over batch handled by grid dim 1.
        b = tl.program_id(1)
        x_idx = b * seq_len * height + src_seq * height + col
        val = tl.load(x_ptr + x_idx, mask=valid, other=0.0)
        # write to both copies
        out_first = b * copy_len + offs
        out_second = copy_len + b * copy_len + offs
        tl.store(out_ptr + out_first, val, mask=mask)
        tl.store(out_ptr + out_second, val, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        batch, seq_len, height = x.shape
        out_seq = seq_len + self.pad_left + self.pad_right
        out = torch.empty((2, batch, out_seq, height), device=x.device, dtype=x.dtype)
        copy_len = out_seq * height
        BLOCK = _next_pow2(max(height, 256))
        # grid: enough programs to cover copy_len with BLOCK tiles, and batch
        programs = (copy_len + BLOCK - 1) // BLOCK
        grid = (programs, batch)
        _pad_stack_kernel[grid](
            x, out, seq_len, height, self.pad_left, self.pad_right,
            2 * copy_len, BLOCK=BLOCK,
        )
        return out
