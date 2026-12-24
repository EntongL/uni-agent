import torch
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_where_kernel(X, Out, xor_value, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    x_xor = x ^ xor_value
    out = tl.where(x_xor > 0, x, x_xor)
    tl.store(Out + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _bitwise_xor_where_kernel[grid](x, out, self.bitwise_xor_value, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
