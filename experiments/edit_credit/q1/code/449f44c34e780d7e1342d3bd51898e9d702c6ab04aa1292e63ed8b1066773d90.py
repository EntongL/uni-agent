import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(x_ptr, out_ptr, in_channels, hw, total, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for start in range(pid0 * BLOCK, total, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        # output flat index -> (b, c, h)
        h = offs % hw
        bc = offs // hw
        c = bc % in_channels
        b = bc // in_channels
        # GLU(dim=1): split channel dim in half
        # a = x[b, c, :], bval = x[b, c + in_channels, :]
        x_base = b * (2 * in_channels) * hw + h
        a = tl.load(x_ptr + x_base + c * hw, mask=mask, other=0.0)
        bval = tl.load(x_ptr + x_base + (c + in_channels) * hw, mask=mask, other=0.0)
        la = tl.log(a + 1.0)
        lb = tl.log(bval + 1.0)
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
