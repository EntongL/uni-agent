import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(x_ptr, out_ptr, in_channels, hw, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles a chunk of the flattened output (batch, in_channels, hw)
    # output element (b, c, h) = log1p(x[b, 2c, h]) * sigmoid(log1p(x[b, 2c+1, h]))
    # flatten: index = ((b * in_channels + c) * hw + h)
    # x index for first half: ((b * (2*in_channels) + 2c) * hw + h)
    # x index for second half: ((b * (2*in_channels) + 2c+1) * hw + h)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < total
    # decompose output flat index
    h = offs % hw
    bc = offs // hw
    c = bc % in_channels
    b = bc // in_channels
    x_base = b * (2 * in_channels) * hw + h
    a = tl.load(x_ptr + x_base + (2 * c) * hw, mask=mask, other=0.0)
    bval = tl.load(x_ptr + x_base + (2 * c + 1) * hw, mask=mask, other=0.0)
    la = tl.log1p(a)
    lb = tl.log1p(bval)
    result = la * tl.sigmoid(lb)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch, self.in_channels, x.shape[2], x.shape[3]),
                          dtype=x.dtype, device=x.device)
        total = batch * self.in_channels * hw
        BLOCK = 1024
        grid = (256,)
        _log1p_glu_kernel[grid](
            x, out, self.in_channels, hw, total, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
