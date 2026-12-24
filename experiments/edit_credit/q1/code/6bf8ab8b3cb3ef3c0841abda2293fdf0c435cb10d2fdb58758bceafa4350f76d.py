import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_roll_kernel(x_ptr, out_ptr, channels, seq_len, total,
                     BLOCK: tl.constexpr):
    half = channels // 2
    for offset in range(0, total, tl.num_programs(0) * BLOCK):
        out_idx = offset + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = out_idx < total
        s = out_idx % seq_len
        bc = out_idx // seq_len
        c = bc % half
        b = bc // half
        # prev_s = (s - 1) % seq_len, handle wraparound explicitly
        prev_s = tl.where(s == 0, seq_len - 1, s - 1)
        a_val = tl.load(x_ptr + (b * channels + c) * seq_len + prev_s,
                        mask=mask, other=0.0)
        b_val = tl.load(x_ptr + (b * channels + half + c) * seq_len + prev_s,
                        mask=mask, other=0.0)
        result = a_val * tl.sigmoid(b_val)
        tl.store(out_ptr + out_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        batch, channels, seq_len = x.shape
        half = channels // 2
        out = torch.empty((batch, half, seq_len),
                          device=x.device, dtype=x.dtype)
        total = batch * half * seq_len
        BLOCK = 256
        grid = (256,)
        _glu_roll_kernel[grid](x, out, channels, seq_len, total, BLOCK=BLOCK)
        return out
