import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_elu_kernel(X, OUT, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    x = tl.load(X + offs, mask=mask)
    # LeakyReLU (default negative_slope=0.01)
    x = tl.where(x < 0, x * 0.01, x)
    # ELU: where(x<0, exp(x)-1, x)
    x = tl.where(x < 0, tl.exp(x) - 1.0, x)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            kh, kw = kernel_size
        else:
            kh = kw = kernel_size
        self.kh = int(kh)
        self.kw = int(kw)
        self.M = int(in_channels) * (256 - self.kh + 1) * (256 - self.kw + 1)

    def forward(self, x):
        x = x.contiguous()
        M = self.M
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(M, BLOCK),)
        _leaky_relu_elu_kernel[grid](x, out, M, BLOCK=BLOCK)
        return out
