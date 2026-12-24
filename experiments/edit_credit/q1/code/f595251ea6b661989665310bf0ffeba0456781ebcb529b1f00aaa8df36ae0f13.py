import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cospad1d_kernel(x_ptr, out_ptr,
                     L_in, L_out, pad_l,
                     pv, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    c0 = tl.program_id(1)
    offs = c0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < L_out
    # source column in x for this output column
    src = offs - pad_l
    in_range = (src >= 0) & (src < L_in) & m
    val = tl.load(x_ptr + r * L_in + src, mask=in_range, other=0.0)
    val = tl.where(in_range, val, pv)
    val = tl.cos(val)
    tl.store(out_ptr + r * L_out + offs, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.padding_size = tuple(int(v) for v in padding_size)
        self.padding_value = float(padding_value)

    def forward(self, x):
        R, L_in = x.shape
        pad_l, pad_r = self.padding_size
        L_out = L_in + pad_l + pad_r
        x = x.contiguous()
        out = torch.empty((R, L_out), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (R, triton.cdiv(L_out, BLOCK_SIZE))
        _cospad1d_kernel[grid](
            x, out,
            L_in, L_out, pad_l,
            self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
