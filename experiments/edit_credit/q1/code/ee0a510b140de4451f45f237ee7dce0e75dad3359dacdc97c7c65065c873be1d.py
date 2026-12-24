import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tile_stride = num_progs * BLOCK_SIZE
    for base in range(0, n_elements, tile_stride):
        offs = base + pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x / divisor, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 4096
        grid = (256,)
        _div_kernel[grid](x, out, n, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
