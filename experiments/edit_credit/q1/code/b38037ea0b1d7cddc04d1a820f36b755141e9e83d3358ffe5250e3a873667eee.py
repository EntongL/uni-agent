import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_cat_kernel(X, Out, total, C, HW, BLOCK: tl.constexpr):
    # out[n, c, hw] = x[n, c%C, hw] ** 2   (cat along channel dim)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    CHW = C * HW
    for start in range(pid * BLOCK, total, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        n = idx // (2 * CHW)
        rem = idx - n * (2 * CHW)
        c = rem // HW
        hw = rem - c * HW
        c_src = c % C
        src = n * CHW + c_src * HW + hw
        x = tl.load(X + src, mask=mask)
        tl.store(Out + idx, x * x, mask=mask)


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
        N, C, H, W = x.shape
        out = torch.empty((N, 2 * C, H, W), device=x.device, dtype=x.dtype)
        total = N * 2 * C * H * W
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _pow_cat_kernel[grid](x, out, total, C, H * W, BLOCK=BLOCK)
        return out
