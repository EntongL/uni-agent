import torch
import triton
import triton.language as tl


@triton.jit
def _xor_where_kernel(x_ptr, out_ptr, v, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x_xor = x ^ v
    # exact signed "x_xor > 0": positive iff sign bit (bit 31) is clear
    cond = (x_xor.to(tl.uint64) & 0x80000000) == 0
    res = tl.where(cond, x, x_xor)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _xor_where_kernel[grid](x, out, self.bitwise_xor_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
