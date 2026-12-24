import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cos_kernel(x_ptr, out_ptr,
                    pad_l, pad_r, pad_val,
                    B, W, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base_out = out_ptr + row * (W + pad_l + pad_r)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    # src_col = out_col - pad_l ; valid when pad_l <= out_col < pad_l + W
    valid = (offs >= pad_l) & (offs < pad_l + W)
    src = x_ptr + row * W + (offs - pad_l)
    val = tl.load(src, mask=valid & mask, other=pad_val)
    res = tl.cos(val)
    tl.store(base_out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        pad_l = int(padding_size[0])
        pad_r = int(padding_size[1])
        self.pad_l = pad_l
        self.pad_r = pad_r
        self.pad_val = float(padding_value)

    def forward(self, x):
        B, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, W + self.pad_l + self.pad_r), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W + self.pad_l + self.pad_r)
        _pad_cos_kernel[(B,)](
            x, out,
            self.pad_l, self.pad_r, self.pad_val,
            B, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
