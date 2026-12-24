import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(n_elements, BLOCK)
    for off in range(pid * BLOCK, total, num_progs):
        idx = off * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        ch = (idx // (n_elements // 3)) % 3
        w = tl.load(weight_ptr + ch, mask=mask)
        y = tl.where(x > 0, x, w * x)
        y = tl.sin(y)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.in_channels = in_channels
        self.num_parameters = num_parameters
        self.prelu_weight = nn.Parameter(torch.ones(num_parameters))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        _prelu_sin_kernel[grid](x, self.prelu_weight, out, n_elements, BLOCK=4096)
        return out
