import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(a_ptr, b_ptr, c_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    # elementwise torch.remainder == numpy.mod (sign follows divisor)
    c = a - b * tl.floor(a / b)
    tl.store(c_ptr + offs, c, mask=mask)


@triton.jit
def _equal_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # out_ptr: 0 -> all equal (True), 1 -> any differ (False)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    differ = (a != b)
    # sum of differ over block
    cnt = tl.sum(tl.where(differ & mask, 1, 0))
    tl.store(out_ptr + 1, cnt)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        a = self.dividend
        b = self.divisor
        r = self.result
        shape = a.shape
        N = a.numel()
        c = torch.empty_like(a)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_kernel[(grid,)](a, b, c, N, BLOCK_SIZE=BLOCK_SIZE)
        eq_cnt = torch.zeros(2, dtype=torch.int32, device=a.device)
        BLOCK2 = 1024
        grid2 = (triton.cdiv(N, BLOCK2),)
        _equal_kernel[(grid2,)](c, r, eq_cnt, N, BLOCK_SIZE=BLOCK2)
        equal_result = bool(eq_cnt[1].item() == 0)
        return c, equal_result
