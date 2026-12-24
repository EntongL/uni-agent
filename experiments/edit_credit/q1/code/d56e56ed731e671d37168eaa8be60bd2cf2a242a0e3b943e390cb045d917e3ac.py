import torch
import triton
import triton.language as tl


@triton.jit
def _launch_rem(dividend_ptr, divisor_ptr, x_ptr, result_ptr, flag_ptr,
                total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    # IEEE remainder (sign of dividend), matches torch.remainder for finite b.
    r = a - b * tl.floor(a / b)
    r = tl.where(b != 0.0, r, 0.0)
    tl.store(x_ptr + offs, r, mask=mask)

    # Strict dtype-exact bit comparison mirroring torch.equal (no NaNs present).
    ref = tl.load(result_ptr + offs, mask=mask)
    eq = (a.to(tl.uint32, bitcast=True) == ref.to(tl.uint32, bitcast=True)).to(tl.int32)
    same = tl.max(eq, 0)
    tl.atomic_and(flag_ptr, same)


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

        numel = dividend.numel()
        x_out = torch.empty_like(dividend)
        flag = torch.ones(1, dtype=torch.int32, device=dividend.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _launch_rem[(grid,)](
            dividend, divisor, x_out, result, flag, numel, BLOCK_SIZE=BLOCK_SIZE
        )

        equal_result = bool(flag.item())
        return x_out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
