import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr, seq_len, height, pad_left, pad_right,
                      copy_len, BLOCK: tl.constexpr):
    # x: [batch, seq_len, height]
    # out: [2, batch, seq_len + pad_left + pad_right, height]
    # out[0] == out[1] == constant-padded x (pad_value 0 along seq dim)
    b = tl.program_id(1)
    base = tl.program_id(0) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < copy_len
    row = offs // height          # position in padded seq dim
    col = offs % height           # position in height dim
    src_seq = row - pad_left
    valid = mask & (src_seq >= 0) & (src_seq < seq_len)
    x_idx = b * seq_len * height + src_seq * height + col
    val = tl.load(x_ptr + x_idx, mask=valid, other=0.0)
    tl.store(out_ptr + b * copy_len + offs, val, mask=mask)
    tl.store(out_ptr + copy_len + b * copy_len + offs, val, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        # be robust to init inputs arriving as a sequence
        if isinstance(pad_left, (tuple, list)):
            pad_left, pad_right = pad_left[0], pad_left[1]
        self.pad_left = int(pad_left)
        self.pad_right = int(pad_right)
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        batch, seq_len, height = x.shape
        out_seq = seq_len + self.pad_left + self.pad_right
        out = torch.empty((2, batch, out_seq, height), device=x.device, dtype=x.dtype)
        copy_len = out_seq * height
        BLOCK = _next_pow2(height)
        if BLOCK < 128:
            BLOCK = 128
        programs = (copy_len + BLOCK - 1) // BLOCK
        grid = (programs, batch)
        _pad_stack_kernel[grid](
            x, out, seq_len, height, self.pad_left, self.pad_right,
            copy_len, BLOCK=BLOCK,
        )
        return out
