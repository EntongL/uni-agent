import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(dividend_ptr, divisor_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    r = a - b * tl.floor(a / b)
    tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _equal_kernel(a_ptr, b_ptr, flag_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    diff = tl.abs(a - b)
    any_ne = tl.max(tl.where(diff > 0, 1, 0), axis=0)
    tl.store(flag_ptr + pid, any_ne)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        dividend = self.dividend
        divisor = self.divisor
        result = self.result
        x = x.reshape(1)  # placeholder; operator is independent of x
        out = torch.empty_like(dividend)
        n_elements = dividend.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_kernel[grid](dividend, divisor, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        eq_block = 1024
        eq_grid = (triton.cdiv(n_elements, eq_block),)
        flags = torch.empty(eq_grid[0], dtype=torch.int32, device=dividend.device)
        _equal_kernel[eq_grid](out, result, flags, n_elements, BLOCK_SIZE=eq_block)
        equal_result = bool((flags.sum().item() == 0))
        return out, equal_result
