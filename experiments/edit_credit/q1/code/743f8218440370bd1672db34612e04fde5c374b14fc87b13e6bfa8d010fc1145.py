import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    seq_length, height, pad_left, pad_right, pad_value,
    BLOCK_H: tl.constexpr, BLOCK_S: tl.constexpr,
):
    batch = tl.num_programs(0)
    seq_new = seq_length + pad_left + pad_right
    # each program handles one batch element
    b = tl.program_id(0)

    for s0 in range(0, seq_new, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        h = tl.arange(0, BLOCK_H)
        s_mask = s < seq_new
        h_mask = h < height
        mask = s_mask[:, None] & h_mask[None, :]

        src_s = s - pad_left
        src_mask = mask & (src_s >= 0) & (src_s < seq_length)
        vals = tl.load(
            x_ptr + ((b * seq_length + src_s) * height + h)[None, :, :]
            .reshape(1, BLOCK_S, BLOCK_H),
            mask=src_mask,
            other=pad_value,
        )
        # out shape: (2, batch, seq_new, height)
        # stack puts x at [0, b, s, h] and [1, b, s, h]
        out_idx = ((0 * batch + b) * seq_new + s) * height + h
        tl.store(out_ptr + out_idx[None, :, :].reshape(1, BLOCK_S, BLOCK_H),
                 vals, mask=mask)
        out_idx2 = ((1 * batch + b) * seq_new + s) * height + h
        tl.store(out_ptr + out_idx2[None, :, :].reshape(1, BLOCK_S, BLOCK_H),
                 vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        out = torch.empty((2, batch, seq_length + self.pad_left + self.pad_right, height),
                          dtype=x.dtype, device=x.device)
        grid = (batch,)
        _pad_stack_kernel[grid](
            x, out, seq_length, height,
            self.pad_left, self.pad_right, self.pad_value,
            BLOCK_H=triton.next_power_of_2(height),
            BLOCK_S=64,
        )
        return out
