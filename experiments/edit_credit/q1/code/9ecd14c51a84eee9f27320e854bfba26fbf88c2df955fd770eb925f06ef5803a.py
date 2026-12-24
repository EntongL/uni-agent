import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_kernel(dividend_ptr, divisor_ptr, result_ptr, rem_out_ptr, eq_out_ptr,
                   n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    r = a - tl.floor(a / b) * b
    tl.store(rem_out_ptr + offs, r, mask=mask)
    rp = tl.load(result_ptr + offs, mask=mask)
    eq = (r == rp).to(tl.int32)
    eq = tl.where(mask, eq, 1)
    all_eq = tl.min(eq)
    tl.store(eq_out_ptr + pid, all_eq)


def _remainder_triton(dividend, divisor, result):
    n = dividend.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    rem_out = torch.empty_like(dividend)
    eq_out = torch.empty(grid[0], dtype=torch.int32, device=dividend.device)
    _rem_eq_kernel[grid](dividend, divisor, result, rem_out, eq_out,
                         n, BLOCK_SIZE=BLOCK_SIZE)
    return rem_out, eq_out


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        x, eq_out = _remainder_triton(self.dividend, self.divisor, self.result)
        equal_result = bool(eq_out.min().item())
        return x, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
