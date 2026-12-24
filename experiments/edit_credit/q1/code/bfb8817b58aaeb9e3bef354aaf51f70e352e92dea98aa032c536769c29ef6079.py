import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_stack_kernel(X, Out,
                        seq_len, padded_len, height,
                        pad_left, pad_right, pad_value,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < padded_len * height

    i = offs // height
    k = offs % height
    j = i - pad_left

    src_ok = (j >= 0) & (j < seq_len)
    x_mask = mask & src_ok
    x_ptrs = X + (i * seq_len + j) * height + k
    x_val = tl.load(x_ptrs, mask=x_mask, other=0.0)

    val = tl.where(src_ok, x_val, pad_value)
    o_ptrs = Out + offs
    tl.store(o_ptrs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, seq_len, height = x.shape
        padded_len = seq_len + self.pad_left + self.pad_right
        out = torch.empty((2, B, padded_len, height), device=x.device, dtype=x.dtype)

        total = padded_len * height
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad1d_stack_kernel[grid](
            x, out,
            seq_len, padded_len, height,
            self.pad_left, self.pad_right, self.pad_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
