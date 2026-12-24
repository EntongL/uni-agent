import torch
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_where_kernel(xp, op, n, xv, B: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    m = offs < n
    x = tl.load(xp + offs, mask=m)
    x_xor = x ^ xv
    out = tl.where(x_xor > 0, x, x_xor)
    tl.store(op + offs, out, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        B = 128
        g = triton.cdiv(n, B)
        if g > 65535:
            g = 65535
        _bitwise_xor_where_kernel[(g,)](x, out, n, self.bitwise_xor_value, B=B)
        return out


def get_inputs():
    return [torch.randn(3, 5, 200, 200).int()]


def get_init_inputs():
    return [3, 10]
