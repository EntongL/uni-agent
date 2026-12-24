import torch
import triton
import triton.language as tl


@triton.jit
def _xor_where_kernel(X, OUT, XOR_VAL, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    x_xor = x ^ XOR_VAL
    out = tl.where(x_xor > 0, x, x_xor)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _xor_where_kernel[grid](x, out, self.bitwise_xor_value, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
