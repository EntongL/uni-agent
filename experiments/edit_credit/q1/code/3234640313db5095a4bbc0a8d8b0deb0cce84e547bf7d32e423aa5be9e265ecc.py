import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * x
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _cat_kernel(Pow, Out, C, H, W, BLOCK: tl.constexpr):
    # Each program handles one spatial position (h,w) and all channels.
    # out[n, 0:C, h, w] = pow[n, :, h, w]
    # out[n, C:2C, h, w] = pow[n, :, h, w]
    hw = tl.program_id(0)
    n = tl.program_id(1)
    base = n * C * H * W + hw
    for c0 in tl.range(0, C, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        mask = c < C
        val = tl.load(Pow + base + c, mask=mask)
        tl.store(Out + base + c, val, mask=mask)
        tl.store(Out + base + C + c, val, mask=mask)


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
        grid_pow = (triton.cdiv(n_elements, BLOCK),)
        _pow_kernel[grid_pow](x, pow_buf, n_elements, BLOCK=BLOCK)

        BLOCK_C = 128
        grid_cat = (H * W, N)
        _cat_kernel[grid_cat](pow_buf, out, C, H, W, BLOCK=BLOCK_C)
        return out
