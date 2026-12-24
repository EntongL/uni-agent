import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    batch, seq_len, height,
    pad_left, pad_right, pad_value,
    BLOCK: tl.constexpr,
):
    # Output shape: (batch, 2, seq_len + pad_left + pad_right, height)
    # out[b, s, t, h] = padded_x[b, t, h] where padded_x is x padded along seq dim
    # padded_x[b, t, h] = x[b, t - pad_left, h] if pad_left <= t < seq_len + pad_left else pad_value
    total_seq = seq_len + pad_left + pad_right
    # Grid over (batch * 2 * total_seq * height) elements, tiled
    total_elems = batch * 2 * total_seq * height
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elems
    # decompose linear index into (b, s, t, h)
    h = offs % height
    tmp = offs // height
    t = tmp % total_seq
    tmp2 = tmp // total_seq
    s = tmp2 % 2
    b = tmp2 // 2
    # source index in x
    src_t = t - pad_left
    valid = (src_t >= 0) & (src_t < seq_len) & mask
    src_off = ((b * seq_len + src_t) * height + h)
    val = tl.load(x_ptr + src_off, mask=valid, other=pad_value)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_len, height = x.shape
        total_seq = seq_len + self.pad_left + self.pad_right
        out = torch.empty((batch, 2, total_seq, height), dtype=x.dtype, device=x.device)
        total_elems = batch * 2 * total_seq * height
        BLOCK = 4096
        grid = (triton.cdiv(total_elems, BLOCK),)
        _pad_stack_kernel[grid](
            x, out,
            batch, seq_len, height,
            self.pad_left, self.pad_right, self.pad_value,
            BLOCK=BLOCK,
        )
        return out
