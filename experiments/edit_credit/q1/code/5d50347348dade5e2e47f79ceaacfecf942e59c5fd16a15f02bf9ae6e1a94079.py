import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(dividend_ptr, divisor_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    # Python % / torch.remainder semantics: result has the sign of the divisor,
    # r = a - b * trunc(a / b)
    q = tl.where(b != 0, tl.math.trunc(a / b), 0.0)
    r = a - b * q
    tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _equal_kernel(a_ptr, b_ptr, flag_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    neq = tl.sum(tl.where((a != b) & mask, 1, 0))
    tl.store(flag_ptr, (neq == 0).to(tl.int32))


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        divd = self.dividend
        divs = self.divisor
        res = self.result
        N = divd.numel()
        out = torch.empty_like(divd)
        flag = torch.zeros(1, dtype=torch.int32, device=divd.device)
        BLOCK = 1024
        _remainder_kernel[(triton.cdiv(N, BLOCK),)](divd, divs, out, N, BLOCK_SIZE=BLOCK)
        _equal_kernel[(triton.cdiv(N, BLOCK),)](out, res, flag, N, BLOCK_SIZE=BLOCK)
        equal_result = flag.item() == 1
        return out, equal_result
