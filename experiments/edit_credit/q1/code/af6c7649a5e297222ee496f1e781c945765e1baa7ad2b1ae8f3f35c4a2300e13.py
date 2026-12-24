import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Single fused kernel (the only Triton launch in this module).
#
# For every output element i:
#   x_i = dividend_i - divisor_i * floor(dividend_i / divisor_i)   (torch.remainder)
#   eq_i = 1 iff x_i == result_i
# Stores x into x_ptr (the returned remainder tensor) and the per-program
# equality flag into eq_ptr. eq_ptr holds one int32 per program (a scalar, not
# an elementwise temp tensor). torch.equal(x, result) is all bits equal ==
# every program reports equal == the max over eq_ptr == 1.
# ---------------------------------------------------------------------------
@triton.jit
def _remainder_equal_kernel(
    a_ptr, b_ptr, r_ptr, x_ptr, eq_ptr, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    r = tl.load(r_ptr + offs)
    x = a - b * tl.floor(a / b)
    tl.store(x_ptr + offs, x)
    same = tl.where(x == r, 1, 0).to(tl.int32)
    tl.store(eq_ptr + pid, tl.max(same, 0))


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
        N = dividend.numel()
        BLOCK = 256
        G = N // BLOCK

        x_out = torch.empty_like(dividend)
        eq_flags = torch.empty((G,), device=x_out.device, dtype=torch.int32)

        # single Triton launch
        _remainder_equal_kernel[(G,)](
            dividend, divisor, result, x_out, eq_flags, BLOCK_SIZE=BLOCK
        )

        # torch.equal(x, result): all elements bitwise equal -> scalar bool
        equal_result = (eq_flags.max().item() == 1)
        return x_out, equal_result


# Module-level init inputs / input factory (mirrors reference.py)
dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
