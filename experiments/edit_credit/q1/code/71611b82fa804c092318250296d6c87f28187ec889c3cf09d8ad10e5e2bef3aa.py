import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Out, total, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    idx = base + tl.arange(0, BLOCK)
    mask = idx < total
    x = tl.load(X + idx, mask=mask, other=1.0)
    tl.store(Out + idx, tl.log(x), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        total = x.numel()
        xlog = torch.empty_like(x)
        BLOCK = 4096
        _log_kernel[(total // BLOCK,)](x, xlog, total, BLOCK=BLOCK)
        return F.conv2d(xlog, self.conv2d.weight, self.conv2d.bias,
                        stride=self.conv2d.stride, padding=self.conv2d.padding)
