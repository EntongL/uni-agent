import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_stack_kernel(X, Out,
                        seq_len, height, padded_height,
                        pad_left, pad_right, pad_value,
                        slice_stride,
                        BLOCK_S: tl.constexpr, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // seq_len
    s0 = pid % seq_len

    # row: seq s in [s0, s0+BLOCK_S)
    s = s0 + tl.arange(0, BLOCK_S)
    smask = s < seq_len

    # column: padded height h in [0, padded_height)
    h = tl.arange(0, BLOCK_H)
    hmask = h < padded_height
    src_h = h - pad_left
    src_ok = (src_h >= 0) & (src_h < height)

    mask = smask[:, None] & hmask[None, :]

    # source X[b, s, src_h]  (X contiguous [B, S, H])
    x_off = ((b * seq_len + s)[:, None] * height + src_h[None, :])
    x_val = tl.load(X + x_off, mask=mask & src_ok[None, :], other=0.0)

    val = tl.where(src_ok[None, :], x_val, pad_value)

    # output Out[2, b, s, h]; both stack slices share the same padded data
    out_off = ((b * seq_len + s)[:, None] * padded_height + h[None, :])
    tl.store(Out + out_off, val, mask=mask)
    tl.store(Out + slice_stride + out_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, seq_len, height = x.shape
        padded_height = height + self.pad_left + self.pad_right
        out = torch.empty((2, B, seq_len, padded_height), device=x.device, dtype=x.dtype)

        BLOCK_H = triton.next_power_of_2(padded_height)
        BLOCK_S = 8
        slice_stride = B * seq_len * padded_height
        grid = (B * seq_len,)
        _pad1d_stack_kernel[grid](
            x, out,
            seq_len, height, padded_height,
            self.pad_left, self.pad_right, self.pad_value,
            slice_stride,
            BLOCK_S=BLOCK_S, BLOCK_H=BLOCK_H,
        )

        return out
