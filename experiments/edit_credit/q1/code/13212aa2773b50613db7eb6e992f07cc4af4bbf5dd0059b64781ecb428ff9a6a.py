import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.log(x), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        log_x = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_LOG = 1024
        grid_log = (triton.cdiv(n_elements, BLOCK_LOG),)
        _log_kernel[grid_log](x, log_x, n_elements, BLOCK=BLOCK_LOG)
        out = F.conv2d(log_x, self.conv2d.weight, self.conv2d.bias,
                       stride=self.conv2d.stride, padding=self.conv2d.padding)
        return out
