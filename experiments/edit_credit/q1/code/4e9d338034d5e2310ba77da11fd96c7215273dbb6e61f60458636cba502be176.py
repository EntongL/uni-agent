import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(dividend_ptr, divisor_ptr, result_ptr, out_ptr, flags_ptr,
                  n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    r = a - b * tl.floor(a / b)
    tl.store(out_ptr + offs, r, mask=mask)
    c = tl.load(result_ptr + offs, mask=mask)
    diff = tl.abs(r - c)
    any_ne = tl.max(tl.where(diff > 0, 1, 0), axis=0)
    tl.store(flags_ptr + pid, any_ne)


@triton.jit
def _final_equal_kernel(flags_ptr, out_flag_ptr, n_flags, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_flags
    f = tl.load(flags_ptr + offs, mask=mask)
    any_ne = tl.max(tl.where(f != 0, 1, 0), axis=0)
    tl.store(out_flag_ptr, 1 - any_ne)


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
        out = torch.empty_like(dividend)
        n_elements = dividend.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        flags = torch.empty(grid[0], dtype=torch.int32, device=dividend.device)
        out_flag = torch.empty(1, dtype=torch.int32, device=dividend.device)
        _fused_kernel[grid](dividend, divisor, result, out, flags,
                            n_elements, BLOCK_SIZE=BLOCK_SIZE)
        _final_equal_kernel[(1,)](flags, out_flag, grid[0], BLOCK_SIZE=1024)
        equal_result = (out_flag != 0)
        return out, equal_result
