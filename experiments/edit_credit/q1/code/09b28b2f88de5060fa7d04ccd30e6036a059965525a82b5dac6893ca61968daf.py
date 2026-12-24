import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, tl.math.log(x), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        # Step 1: compute log(x) in Triton
        log_x = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        _log_kernel[grid](x, log_x, n_elements, BLOCK=4096)

        # Step 2: conv2d using the learned weights
        out = F.conv2d(log_x, self.conv2d.weight, self.conv2d.bias,
                       stride=self.conv2d.stride, padding=self.conv2d.padding)
        return out
