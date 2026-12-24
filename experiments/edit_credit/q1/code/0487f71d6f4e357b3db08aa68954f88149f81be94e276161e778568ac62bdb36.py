import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = x * x
        tl.store(Out + offs, y, mask=mask)


@triton.jit
def _cat_kernel(Pow, Out, C, HW, N, BLOCK: tl.constexpr):
    # out[n, c, hw] = pow[n, c, hw] and out[n, C+c, hw] = pow[n, c, hw]
    # Flatten over (c, hw). Each program handles a tile of the first half.
    total = C * HW
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, total, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx // HW
        hw = idx % HW
        base = idx
        val = tl.load(Pow + base, mask=mask)
        tl.store(Out + base, val, mask=mask)
        tl.store(Out + base + C * HW, val, mask=mask)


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
        device = x.device
        dtype = x.dtype
        pow_buf = torch.empty_like(x)
        out = torch.empty((N, 2 * C, H, W), device=device, dtype=dtype)

        n_elements = N * C * H * W
        BLOCK = 1024
        _pow_kernel[(256,)](x, pow_buf, n_elements, BLOCK=BLOCK)

        BLOCK_C = 1024
        _cat_kernel[(256,)](pow_buf, out, C, H * W, N, BLOCK=BLOCK_C)
        return out
