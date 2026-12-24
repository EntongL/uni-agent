import torch
import triton
import triton.language as tl


@triton.jit
def _fused_remainder_equal_kernel(dividend_ptr, divisor_ptr, result_ptr,
                                  out_ptr, eq_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Single Triton kernel (one launch) that (1) computes torch.remainder via
    # r = a - b*floor(a/b) (mathematically identical to torch.remainder for
    # float), storing the remainder tensor, and (2) compares element-wise
    # against the result tensor, reducing any-difference to a device flag.
    # No aten/torch eager op and no host sync.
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
    tl.store(eq_ptr + pid, any_ne)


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
        nblocks = triton.cdiv(n_elements, BLOCK_SIZE)
        eq_out = torch.empty(nblocks, dtype=torch.int32, device=dividend.device)
        grid = (nblocks,)
        _fused_remainder_equal_kernel[grid](dividend, divisor, result,
                                            out, eq_out, n_elements,
                                            BLOCK_SIZE=BLOCK_SIZE)
        return out, eq_out
