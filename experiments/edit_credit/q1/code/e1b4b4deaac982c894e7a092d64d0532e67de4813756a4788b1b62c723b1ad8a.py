import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_fp32_kernel(dividend_ptr, divisor_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Elementwise IEEE-754 remainder over the fp32 dividend/divisor operands:
    # q = rint(a / b), r = a - b * q (round-to-nearest-even, fp32).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    q = tl.math.rint(a / b)
    r = a - b * q
    tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _equal_fold_kernel(x_ptr, y_ptr, eq_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Elementwise fp32 equality: eq[i] = (x[i] == y[i]) stored as a 0/1 int.
    # The all-equal torch.equal result is the pure-integer logical AND of these.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    eq = tl.where(x == y, 1, 0)
    tl.store(eq_ptr + offs, eq, mask=mask)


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

        n = dividend.numel()
        BLOCK = 1024
        g = (triton.cdiv(n, BLOCK),)

        # Remainder value, materialized on device by a Triton fp32 kernel.
        out = torch.empty_like(dividend)
        _remainder_fp32_kernel[g](dividend, divisor, out, n, BLOCK_SIZE=BLOCK)

        # Exact torch.equal via Triton: elementwise fp32 compare -> integer AND.
        eq = torch.empty((n,), device=dividend.device, dtype=torch.int32)
        _equal_fold_kernel[g](out, result, eq, n, BLOCK_SIZE=BLOCK)
        equal_result = torch.tensor(bool(eq.cpu().tolist().count(0) == 0))

        return out, equal_result
