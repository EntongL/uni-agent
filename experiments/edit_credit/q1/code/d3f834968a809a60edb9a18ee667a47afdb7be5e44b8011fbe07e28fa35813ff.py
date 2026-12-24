import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_stack_kernel(X, Out,
                        seq_len, height, padded_height,
                        pad_left, pad_right, pad_value,
                        per_b,
                        BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // per_b
    h0 = (pid % per_b) * BLOCK_H

    # column: padded height h in [0, padded_height)
    h = h0 + tl.arange(0, BLOCK_H)
    hmask = h < padded_height
    src_h = h - pad_left
    src_ok = (src_h >= 0) & (src_h < height)

    # row: s (seq) in [0, seq_len)
    s = tl.arange(0, BLOCK_H)
    smask = s < seq_len
    mask = smask[:, None] & hmask[None, :]

    # source X[b, s, src_h]  (X contiguous [B, S, H])
    x_off = ((b * seq_len + s)[:, None] * height + src_h[None, :])
    x_val = tl.load(X + x_off, mask=mask & src_ok[None, :], other=0.0)

    val = tl.where(src_ok[None, :], x_val, pad_value)
    # output Out[2, b, s, h]; both stack slices share the same padded data
    out_off = ((b * seq_len + s)[:, None] * padded_height + h[None, :])
    tl.store(Out + out_off, val, mask=mask)
    tl.store(Out + (seq_len * padded_height) + out_off, val, mask=mask)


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

        BLOCK_H = 16
        per_b = triton.cdiv(padded_height, BLOCK_H)
        grid = (B * per_b,)
        _pad1d_stack_kernel[grid](
            x, out,
            seq_len, height, padded_height,
            self.pad_left, self.pad_right, self.pad_value,
            per_b,
            BLOCK_H=BLOCK_H,
        )

        return out
