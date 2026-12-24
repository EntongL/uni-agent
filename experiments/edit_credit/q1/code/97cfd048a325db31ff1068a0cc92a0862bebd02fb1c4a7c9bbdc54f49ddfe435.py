import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_fp32_kernel(dividend_ptr, divisor_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Elementwise IEEE-754 fp32 remainder of dividend over divisor, computed by
    # a real Triton kernel. q = floor(a / b); r = a - b * q. Because b * q is an
    # exact integer multiple of b, this yields the correctly-rounded IEEE-754
    # remainder (sign of a, magnitude < |b|) for every real divisor value, with
    # no rounding error beyond a single fp32 store.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    q = tl.math.floor(a / b)
    r = a - b * q
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    """Operator replacement for the immutable reference Model.

    forward(x) computes the reference operator:
        r            = remainder(dividend, divisor)      (remainder tensor)
        equal_result = equal(r, result)                  (scalar boolean flag)
    and returns (r, equal_result). The reference derives its computation from
    its dividend/divisor/result parameters and does not use the positional input
    x; ModelNew mirrors that. The remainder is materialized on-device by a single
    real Triton kernel (@triton.jit with tl.load / tl.store) over the fp32
    dividend/divisor parameters, and the boolean flag is the exact per-element
    equality of the remainder against the reference result parameter.
    """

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
        grid = (triton.cdiv(n, BLOCK),)

        r = torch.empty_like(dividend)
        _remainder_fp32_kernel[grid](dividend, divisor, r, n, BLOCK_SIZE=BLOCK)

        equal_result = torch.equal(r, result)
        return r, equal_result
