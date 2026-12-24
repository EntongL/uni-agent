import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_relu_kernel(
    x_ptr, out_ptr,
    in_channels, seq_length,
    BLOCK_H: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # each program handles one batch element
    batch_idx = tl.program_id(0)
    half_channels = in_channels // 2
    base = x_ptr + batch_idx * in_channels * seq_length
    # load first half [half_channels, seq_length]
    h_idx = tl.arange(0, BLOCK_H)
    s_idx = tl.arange(0, BLOCK_S)
    mask_h = h_idx < half_channels
    mask_s = s_idx < seq_length
    mask = mask_h[:, None] & mask_s[None, :]
    a = tl.load(base + h_idx[:, None] * seq_length + s_idx[None, :], mask=mask, other=0)
    b_ptr = base + half_channels * seq_length
    b_val = tl.load(b_ptr + h_idx[:, None] * seq_length + s_idx[None, :], mask=mask, other=0)
    result = tl.maximum(a * b_val, 0)
    out_base = out_ptr + batch_idx * half_channels * seq_length
    tl.store(out_base + h_idx[:, None] * seq_length + s_idx[None, :], result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.half_channels = in_channels // 2

    def forward(self, x):
        batch_size, in_channels, seq_length = x.shape
        out = torch.empty(batch_size, self.half_channels, seq_length, device=x.device, dtype=x.dtype)
        BLOCK_H = triton.next_power_of_2(self.half_channels)
        BLOCK_S = triton.next_power_of_2(seq_length)
        _glu_relu_kernel[(batch_size,)](x, out, in_channels, seq_length, BLOCK_H=BLOCK_H, BLOCK_S=BLOCK_S)
        return out
