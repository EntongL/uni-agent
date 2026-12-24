import torch
import triton
import triton.language as tl


@triton.jit
def _xor_where_kernel(X, OUT, XOR_VALUE, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    xv = tl.cast(x, tl.int32)
    xv = xv ^ XOR_VALUE
    xv_pos = xv > 0
    xv = tl.cast(xv, x.dtype)
    out = tl.where(xv_pos, x, xv)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _xor_where_kernel[grid](x, out, self.bitwise_xor_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
