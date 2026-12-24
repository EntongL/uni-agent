import torch
import triton
import triton.language as tl


@triton.jit
def _xor_where_kernel_1d(X, Y, N, XOR_VAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.bitwise_xor(x, positive python int) == x ^ val on two's-complement int32
    x_xor = x ^ XOR_VAL
    cond = x_xor > 0
    res = tl.where(cond, x, x_xor)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = int(bitwise_xor_value)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _xor_where_kernel_1d[(grid,)](x, out, N, self.bitwise_xor_value, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    m = ModelNew(3, 10)
    x = torch.randn(3, 5, 200, 200).int()
    ref_x = x.clone()
    ref = torch.where(torch.bitwise_xor(ref_x, 10) > 0, ref_x, torch.bitwise_xor(ref_x, 10))
    got = m(x)
    print("max diff", (ref - got).abs().max().item())
    print("equal", torch.equal(ref, got))
