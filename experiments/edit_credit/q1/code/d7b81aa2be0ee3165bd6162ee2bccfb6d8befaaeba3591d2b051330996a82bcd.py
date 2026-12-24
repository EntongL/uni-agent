import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    batch, seq_len, height, pad_left, pad_right, pad_value,
    BLOCK: tl.constexpr,
):
    # out shape: (2, batch, seq_len + pad_left + pad_right, height)
    # out[0] == out[1] == padded x
    total_new_seq = seq_len + pad_left + pad_right
    # each program handles one (batch, new_seq_index) row of height elements
    row = tl.program_id(0)
    b = row // total_new_seq
    ns = row % total_new_seq
    src_s = ns - pad_left
    h = tl.arange(0, BLOCK)
    mask_h = h < height
    if (src_s >= 0) & (src_s < seq_len):
        vals = tl.load(x_ptr + (b * seq_len + src_s) * height + h, mask=mask_h, other=0)
    else:
        vals = tl.full([BLOCK], pad_value, dtype=x_ptr.dtype.element_ty)
    out_base = ((0 * batch + b) * total_new_seq + ns) * height
    tl.store(out_ptr + out_base + h, vals, mask=mask_h)
    out_base2 = ((1 * batch + b) * total_new_seq + ns) * height
    tl.store(out_ptr + out_base2 + h, vals, mask=mask_h)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        batch, seq_len, height = x.shape
        total_new_seq = seq_len + self.pad_left + self.pad_right
        out = torch.empty((2, batch, total_new_seq, height), dtype=x.dtype, device=x.device)
        grid = (batch * total_new_seq,)
        block = _next_pow2(height)
        _pad_stack_kernel[grid](
            x, out, batch, seq_len, height, self.pad_left, self.pad_right, self.pad_value,
            BLOCK=block,
        )
        return out
