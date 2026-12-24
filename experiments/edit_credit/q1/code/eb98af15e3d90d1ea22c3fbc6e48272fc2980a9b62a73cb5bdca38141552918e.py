import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    batch, seq_length, height,
    pad_left, pad_right, pad_value,
    BLOCK: tl.constexpr,
):
    # ConstantPad1d pads the LAST dimension (height).
    # x shape: [batch, seq_length, height]
    # padded shape: [batch, seq_length, height + pad_left + pad_right]
    # output = stack([padded, padded]) -> [2, batch, seq_length, padded_height]
    padded_height = height + pad_left + pad_right
    sh = seq_length * padded_height  # elements per (copy, batch) block
    total = 2 * batch * sh

    num_prog = tl.num_programs(0)
    for start in range(0, total, num_prog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        # idx = ((copy * batch + b) * sh + s * padded_height + ph)
        rem = offs % sh
        row = offs // sh  # copy * batch + b
        s = rem // padded_height
        ph = rem % padded_height
        # source height index: ph - pad_left, valid if 0 <= ph-pad_left < height
        src_h = ph - pad_left
        valid = mask & (src_h >= 0) & (src_h < height)
        # x flatten: [batch, seq_length, height] -> b*(seq_length*height) + s*height + h
        b = row % batch
        src_idx = b * (seq_length * height) + s * height + src_h
        val = tl.load(x_ptr + src_idx, mask=valid, other=0.0)
        val = tl.where(valid, val, pad_value)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        padded_height = height + self.pad_left + self.pad_right
        out = torch.empty((2, batch, seq_length, padded_height), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_stack_kernel[grid](
            x, out,
            batch, seq_length, height,
            self.pad_left, self.pad_right, self.pad_value,
            BLOCK=BLOCK,
        )
        return out
