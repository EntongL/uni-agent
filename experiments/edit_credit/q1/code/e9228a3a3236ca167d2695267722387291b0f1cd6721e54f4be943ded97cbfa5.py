import torch
import triton
import triton.language as tl


@triton.jit
def _xor_where_kernel(x_ptr, out_ptr, xor_value, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # bitwise XOR against scalar; x is signed int32
    x_xor = x ^ xor_value
    sel = tl.where(x_xor > 0, x, x_xor)
    tl.store(out_ptr + offs, sel, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _xor_where_kernel[grid](
            x, out, self.bitwise_xor_value, numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
