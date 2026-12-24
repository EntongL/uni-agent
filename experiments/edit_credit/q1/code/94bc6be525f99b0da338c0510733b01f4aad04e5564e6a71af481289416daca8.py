import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: elementwise integer-style remainder, remainder(a, b) == a - b*floor(a/b)
# Matches torch.remainder semantics (truncates toward negative infinity).
# ---------------------------------------------------------------------------
@triton.jit
def _remainder_kernel(a_ptr, b_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    out = a - b * tl.floor(a / b)
    tl.store(out_ptr + offs, out)


# ---------------------------------------------------------------------------
# Kernel 2: elementwise bitwise equality -> 0/1, one program per 256 block.
# ---------------------------------------------------------------------------
@triton.jit
def _eq_elem_kernel(a_ptr, b_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    same = tl.where(a == b, 1, 0).to(tl.int32)
    tl.store(out_ptr + offs, same)


# ---------------------------------------------------------------------------
# Kernel 3: reduce the per-element 0/1 buffer to a single all-equal scalar.
# Launch grid=(1,); loops tiles over all elements. Writes one int32 to out[0].
# ---------------------------------------------------------------------------
@triton.jit
def _eq_reduce_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    total = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        a = tl.load(a_ptr + offs, mask=mask)
        b = tl.load(b_ptr + offs, mask=mask)
        same = tl.where(a == b, 1, 0).to(tl.int32)
        total += tl.sum(same)
    tl.store(out_ptr, total)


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

        x_out = torch.empty_like(dividend)
        BLOCK = 256
        _remainder_kernel[(N // BLOCK,)](dividend, divisor, x_out, BLOCK_SIZE=BLOCK)

        # torch.equal(x, result) -> single bool; 1 iff every element bitwise equal
        flag = torch.empty((1,), device=x_out.device, dtype=torch.int32)
        _eq_reduce_kernel[(1,)](x_out, result, flag, N, BLOCK_SIZE=BLOCK)

        equal_result = torch.as_tensor(
            bool(flag.item()), device=x_out.device, dtype=torch.bool
        )
        return x_out, equal_result


# Module-level init inputs / input factory (mirrors reference.py)
dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
