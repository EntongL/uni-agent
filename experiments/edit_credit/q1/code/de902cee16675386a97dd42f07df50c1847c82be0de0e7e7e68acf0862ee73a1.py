import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad_kernel(
    x_ptr,
    out_ptr,
    n_elem,
    out_len,
    left,
    right,
    value,
    BLOCK: tl.constexpr,
):
    # each program handles one (batch, channel) row
    row = tl.program_id(0)
    out_base = row * out_len
    x_base = row * (out_len - left - right)
    offs = tl.arange(0, BLOCK)
    for start in range(0, out_len, BLOCK):
        idx = start + offs
        mask = idx < out_len
        src = idx - left
        src_mask = mask & (src >= 0) & (src < (out_len - left - right))
        x = tl.load(x_ptr + x_base + src, mask=src_mask, other=0.0)
        r = tl.math.rsqrt(x)
        res = tl.where(src_mask, r, value)
        tl.store(out_ptr + out_base + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.padding = padding
        self.value = value

    def forward(self, x):
        batch, channels, length = x.shape
        left, right = self.padding
        out_len = length + left + right
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)
        n_rows = batch * channels
        BLOCK = 256
        _rsqrt_pad_kernel[(n_rows,)](
            x,
            out,
            length,
            out_len,
            left,
            right,
            self.value,
            BLOCK=BLOCK,
        )
        return out
