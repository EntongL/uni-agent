import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_roll_kernel(x_ptr, out_ptr, channels, seq_len,
                     BLOCK_C: tl.constexpr, BLOCK_S: tl.constexpr):
    b = tl.program_id(0)
    c_off = tl.program_id(1) * BLOCK_C
    s_off = tl.program_id(2) * BLOCK_S

    c_idx = c_off + tl.arange(0, BLOCK_C)
    s_idx = s_off + tl.arange(0, BLOCK_S)
    c_mask = c_idx < channels
    s_mask = s_idx < seq_len

    # x shape: (batch, 2*channels, seq_len); GLU dim=1 splits channels in half
    half = channels // 2
    a = tl.load(x_ptr + (b * (2 * channels) + c_idx) * seq_len + s_idx,
                mask=c_mask & s_mask, other=0.0)
    bpart = tl.load(x_ptr + (b * (2 * channels) + half + c_idx) * seq_len + s_idx,
                    mask=c_mask & s_mask, other=0.0)
    gate = tl.sigmoid(bpart)
    result = a * gate

    # roll by 1 along seq dim: out[s] = result[s-1], out[0] = result[seq_len-1]
    prev_s = (s_idx - 1) % seq_len
    prev = tl.load(x_ptr + (b * (2 * channels) + c_idx) * seq_len + prev_s,
                   mask=c_mask & s_mask, other=0.0)
    prev_gate = tl.sigmoid(tl.load(
        x_ptr + (b * (2 * channels) + half + c_idx) * seq_len + prev_s,
        mask=c_mask & s_mask, other=0.0))
    out_val = prev * prev_gate

    tl.store(out_ptr + (b * channels + c_idx) * seq_len + s_idx, out_val,
             mask=c_mask & s_mask)


class ModelNew(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        out = torch.empty((x.shape[0], self.channels, x.shape[2]),
                          device=x.device, dtype=x.dtype)
        batch, _, seq_len = x.shape
        BLOCK_C = 32
        BLOCK_S = 32
        grid = (batch, (self.channels + BLOCK_C - 1) // BLOCK_C,
                (seq_len + BLOCK_S - 1) // BLOCK_S)
        _glu_roll_kernel[grid](x, out, self.channels, seq_len,
                               BLOCK_C=BLOCK_C, BLOCK_S=BLOCK_S)
        return out
