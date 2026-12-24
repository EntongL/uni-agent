import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(x_ptr, divisor_ptr, out_ptr, total_elements, tile_size):
    pid = tl.program_id(0)
    # loop tiles with tl.num_programs(0)
    num_progs = tl.num_programs(0)
    for offset in range(0, total_elements, tile_size * num_progs):
        idx = offset + pid * tile_size + tl.arange(0, tile_size)
        mask = idx < total_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # sigmoid
        s = tl.sigmoid(x)
        # divisor is shape (1, 64, 1, 1); element index -> channel = (idx // (32*32)) % 64
        # total layout: (128, 64, 32, 32); channel dim is dim 1
        # idx // (32*32) gives (batch*64 + channel); % 64 gives channel
        channel = (idx // (32 * 32)) % 64
        d = tl.load(divisor_ptr + channel, mask=mask)
        result = s / d
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        tile_size = 4096
        grid = (256,)
        _sigmoid_div_kernel[grid](x, self.divisor, out, total_elements, tile_size,
                                  num_warps=8)
        return out
