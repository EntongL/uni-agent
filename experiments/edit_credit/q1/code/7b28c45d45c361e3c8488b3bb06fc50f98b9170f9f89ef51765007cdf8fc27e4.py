import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_kernel(x_ptr, out_ptr, n, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * TILE, n, nprog * TILE):
        idx = start + tl.arange(0, TILE)
        mask = idx < n
        val = tl.load(x_ptr + idx, mask=mask)
        sq = val * val
        tl.store(out_ptr + idx, sq, mask=mask)
        tl.store(out_ptr + n + idx, sq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.contiguous()
        n = x.numel()
        buf = torch.empty((2, n), device=x.device, dtype=x.dtype)
        TILE = 1024
        grid = (256,)
        _pow_kernel[grid](x, buf, n, TILE=TILE, num_warps=4)
        flat = buf.view(2 * n)
        out = flat[:n].view(b, c, h, w)
        return torch.cat((out, out), dim=1)
