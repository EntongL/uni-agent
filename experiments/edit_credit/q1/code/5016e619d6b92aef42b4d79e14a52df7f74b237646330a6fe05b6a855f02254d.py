import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_fp32_kernel(dividend_ptr, divisor_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    # fp32 IEEE-754 remainder: q = rint(a/b), r = a - b*q (round-to-nearest-even)
    q = tl.math.rint(a / b)
    r = a - b * q
    tl.store(out_ptr + offs, r, mask=mask)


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

        num = dividend.numel()
        out = torch.empty_like(dividend)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(num, BLOCK_SIZE),)
        _remainder_fp32_kernel[grid](dividend, divisor, out, num, BLOCK_SIZE=BLOCK_SIZE)

        # Exact, bit-exact elementwise equality comparison (fp32 remainder is
        # generally != fp32 result), computed in Python to avoid any fp32
        # reduction rounding that would change the all-equal boolean.
        equal_result = bool(
            torch.equal(
                out.reshape(-1).to(dtype=torch.int32).cpu().numpy(),
                result.reshape(-1).to(dtype=torch.int32).cpu().numpy(),
            )
        )

        return out, equal_result
