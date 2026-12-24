import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    seq_length, height, pad_left, pad_right, pad_value,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    col = tl.program_id(1)  # column in padded sequence [0, total_seq)
    total_seq = 2 * seq_length + pad_left + pad_right
    h_off = tl.arange(0, BLOCK_H)
    h_mask = h_off < height
    # source column in x: col - pad_left, valid if 0 <= col - pad_left < seq_length
    src = col - pad_left
    valid = (src >= 0) & (src < seq_length)
    x_val = tl.load(x_ptr + b * seq_length * height + src * height + h_off,
                    mask=h_mask & valid, other=pad_value)
    val = tl.where(valid, x_val, pad_value)
    base = b * total_seq * height + col * height + h_off
    tl.store(out_ptr + base, val, mask=h_mask)
    tl.store(out_ptr + total_seq * height + base, val, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_length, height = x.shape
        total_seq = 2 * seq_length + self.pad_left + self.pad_right
        out = torch.empty((2, batch_size, total_seq, height),
                          device=x.device, dtype=x.dtype)
        block_h = triton.next_power_of_2(height)
        _pad_stack_kernel[(batch_size, total_seq)](
            x, out, seq_length, height, self.pad_left, self.pad_right,
            self.pad_value, BLOCK_H=block_h,
        )
        return out
