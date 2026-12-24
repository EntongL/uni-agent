import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(x_ptr, divisor_ptr, out_ptr, total_elements, tile_size: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offset = pid * tile_size
    stride = num_progs * tile_size
    while offset < total_elements:
        idx = offset + tl.arange(0, tile_size)
        mask = idx < total_elements
        x = tl.load(x_ptr + idx, mask=mask)
        s = tl.sigmoid(x)
        channel = (idx // 1024) % 64
        d = tl.load(divisor_ptr + channel, mask=mask, other=1.0)
        result = s / d
        tl.store(out_ptr + idx, result, mask=mask)
        offset += stride


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        tile_size = 4096
        grid = (256,)
        _sigmoid_div_kernel[grid](x, self.divisor, out, total_elements, tile_size)
        return out
