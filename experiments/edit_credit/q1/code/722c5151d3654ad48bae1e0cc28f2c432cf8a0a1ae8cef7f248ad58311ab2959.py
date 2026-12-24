import torch
import triton
import triton.language as tl


@triton.jit
def _rem_equal_kernel(dividend_ptr, divisor_ptr, result_ptr, out_ptr, cnt_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    ref = tl.load(result_ptr + offs, mask=mask, other=0.0)
    # torch.remainder semantics (sign of divisor): r = a - b * floor(a / b)
    q = tl.where(b != 0, tl.floor(a / b), 0.0)
    r = a - b * q
    tl.store(out_ptr + offs, r, mask=mask)
    neq = tl.sum(tl.where((r != ref) & mask, 1, 0))
    tl.atomic_add(cnt_ptr, neq)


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
        cnt = torch.zeros(1, dtype=torch.int32, device=divd.device)
        BLOCK = 1024
        _rem_equal_kernel[(triton.cdiv(N, BLOCK),)](divd, divs, res, out, cnt, N, BLOCK_SIZE=BLOCK)
        equal_result = cnt.item() == 0
        return out, equal_result
