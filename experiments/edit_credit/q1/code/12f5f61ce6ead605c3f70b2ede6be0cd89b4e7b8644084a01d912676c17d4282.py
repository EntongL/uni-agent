import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(X, Y, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    q = x / y
    abs_q = tl.abs(q)
    f = tl.floor(abs_q)
    # trunc(q) = sign(q) * floor(|q|)  -> matches torch.remainder / C fmod
    q_t = tl.where(q < 0, -f, f)
    r = x - y * q_t
    tl.store(OUT + offs, r)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        d = self.dividend
        e = self.divisor
        N = d.numel()
        B = 256
        npg = triton.cdiv(N, B)
        out = torch.empty_like(d)
        _remainder_kernel[(npg,)](d, e, out, BLOCK_SIZE=B)
        equal_result = torch.equal(out, self.result)
        return out, equal_result
