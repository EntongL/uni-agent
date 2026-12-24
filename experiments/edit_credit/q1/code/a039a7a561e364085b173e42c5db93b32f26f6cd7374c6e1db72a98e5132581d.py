import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    seq_length, height, pad_left, pad_right, pad_value,
    BLOCK: tl.constexpr,
):
    # output shape: (batch, 2, seq_length + pad_left + pad_right, height)
    # out[b, 0, t, h] == out[b, 1, t, h] == padded[b, t, h]
    batch = tl.num_programs(0)
    total_seq = seq_length + pad_left + pad_right
    # each program handles one (batch, half) slice, looping over sequence
    b = tl.program_id(0)
    half = tl.program_id(1)  # 0 or 1
    for t0 in range(0, total_seq, BLOCK):
        t = t0 + tl.arange(0, BLOCK)
        t_mask = t < total_seq
        # map output seq index t back to input seq index (t - pad_left)
        src_t = t - pad_left
        valid = t_mask & (src_t >= 0) & (src_t < seq_length)
        # load over height dimension (assumed small, fully vectorized)
        h = tl.arange(0, height)
        x_vals = tl.load(
            x_ptr + ((b * seq_length + src_t) * height) + h,
            mask=valid[:, None], other=pad_value,
        )
        vals = tl.where(valid[:, None], x_vals, pad_value)
        # write to both halves
        out_base = out_ptr + ((b * 2 + half) * total_seq) * height
        tl.store(out_base + t[:, None] * height + h, vals, mask=t_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        out = torch.empty((batch, 2, seq_length + self.pad_left + self.pad_right, height),
                          dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = (batch, 2)
        _pad_stack_kernel[grid](
            x, out, seq_length, height,
            self.pad_left, self.pad_right, self.pad_value,
            BLOCK=BLOCK,
        )
        return out
