import torch
import triton
import triton.language as tl


@triton.jit
def _xor_where_kernel(X, Out, N, xor_val, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xv = x.to(tl.int32)
    xv = xv ^ xor_val
    sel = tl.where(xv > 0, x, xv)
    tl.store(Out + offs, sel, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _xor_where_kernel[grid](x, out, N, self.bitwise_xor_value, BLOCK_SIZE=BLOCK_SIZE)
        return out
