import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    n_elem_x, x_channels, t1_channels, t2_channels, out_channels,
    x_spatial, t1_spatial, t2_spatial, out_spatial,
    divisor,
    BLOCK: tl.constexpr,
):
    nprog = tl.num_programs(0)
    for chunk in range(0, n_elem_x, nprog * BLOCK):
        base = chunk + tl.program_id(0) * BLOCK
        idx = base + tl.arange(0, BLOCK)
        mask = idx < n_elem_x
        batch = idx // (x_channels * x_spatial)
        ch = (idx // x_spatial) % x_channels
        val = tl.load(x_ptr + idx, mask=mask, other=0.0) / divisor
        tl.store(out_ptr + idx, val, mask=mask)
    for chunk in range(0, t1_channels * t1_spatial, nprog * BLOCK):
        base = chunk + tl.program_id(0) * BLOCK
        idx = base + tl.arange(0, BLOCK)
        mask = idx < t1_channels * t1_spatial
        val = tl.load(t1_ptr + (idx // t1_spatial), mask=mask, other=0.0)
        batch = idx // (t1_channels * t1_spatial)
        dst = batch * (out_channels * out_spatial) + x_channels * out_spatial + idx
        tl.store(out_ptr + dst, val, mask=mask)
    for chunk in range(0, t2_channels * t2_spatial, nprog * BLOCK):
        base = chunk + tl.program_id(0) * BLOCK
        idx = base + tl.arange(0, BLOCK)
        mask = idx < t2_channels * t2_spatial
        val = tl.load(t2_ptr + (idx // t2_spatial), mask=mask, other=0.0)
        batch = idx // (t2_channels * t2_spatial)
        dst = batch * (out_channels * out_spatial) + (x_channels + t1_channels) * out_spatial + idx
        tl.store(out_ptr + dst, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch = x.shape[0]
        x_channels = x.shape[1]
        x_spatial = x.numel() // (batch * x_channels)
        t1_channels = self.tensor1.shape[0]
        t2_channels = self.tensor2.shape[0]
        t1_spatial = self.tensor1.numel() // t1_channels
        t2_spatial = self.tensor2.numel() // t2_channels
        out_channels = x_channels + t1_channels + t2_channels
        out_spatial = x_spatial
        n_elem_x = batch * x_channels * x_spatial
        out = torch.empty((batch, out_channels, *x.shape[2:]), device=x.device, dtype=x.dtype)
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            n_elem_x, x_channels, t1_channels, t2_channels, out_channels,
            x_spatial, t1_spatial, t2_spatial, out_spatial,
            self.divisor,
            BLOCK=4096,
            num_warps=8,
        )
        return out
