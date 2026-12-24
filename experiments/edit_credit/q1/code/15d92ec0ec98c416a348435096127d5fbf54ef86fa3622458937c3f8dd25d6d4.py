import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_stack_kernel(X, Out,
                        seq_len, padded_len, height,
                        pad_left, pad_right, pad_value,
                        blocks_per_batch,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // blocks_per_batch
    r = pid % blocks_per_batch
    row0 = r * BLOCK_SIZE
    i = row0 + tl.arange(0, BLOCK_SIZE)
    k = tl.arange(0, BLOCK_SIZE)
    mask = (i < padded_len)[:, None] & (k < height)[None, :]

    j = i - pad_left
    in_range = (j >= 0) & (j < seq_len)
    lm = mask & in_range[:, None]

    x_off = (b * seq_len + j)[:, None] * height + k[None, :]
    x_val = tl.load(X + x_off, mask=lm, other=0.0)

    val = tl.where(in_range[:, None], x_val, pad_value)
    out_off = (b * padded_len + i)[:, None] * height + k[None, :]
    tl.store(Out + out_off, val, mask=mask)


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

        BLOCK_SIZE = 16
        blocks_per_batch = triton.cdiv(padded_len, BLOCK_SIZE)
        grid = (B * blocks_per_batch,)
        _pad1d_stack_kernel[grid](
            x, out,
            seq_len, padded_len, height,
            self.pad_left, self.pad_right, self.pad_value,
            blocks_per_batch,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
