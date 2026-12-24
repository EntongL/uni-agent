import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Remainder kernel: out = a - b*floor(a/b) (== torch.remainder semantics).
# Reads the raw dividend/divisor params and writes the returned tensor x.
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
# Equal kernel: single program over the full tensor. Recomputes
# x = a - b*floor(a/b) elementwise and checks x == result bitwise, reducing
# to one scalar int32 stored at out[0] (1 == all equal). Reads only raw
# params; no elementwise temp tensor.
# ---------------------------------------------------------------------------
@triton.jit
def _equal_kernel(a_ptr, b_ptr, r_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    total = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        a = tl.load(a_ptr + offs, mask=mask)
        b = tl.load(b_ptr + offs, mask=mask)
        r = tl.load(r_ptr + offs, mask=mask)
        x = a - b * tl.floor(a / b)
        same = tl.where(x == r, 1, 0).to(tl.int32)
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
        BLOCK = 256

        # returned tensor x = remainder(dividend, divisor)
        x_out = torch.empty_like(dividend)
        _remainder_kernel[(N // BLOCK,)](dividend, divisor, x_out, BLOCK_SIZE=BLOCK)

        # torch.equal(x, result) -> scalar bool via in-kernel reduction
        flag = torch.empty((1,), device=x_out.device, dtype=torch.int32)
        _equal_kernel[(1,)](dividend, divisor, result, flag, N, BLOCK_SIZE=BLOCK)
        equal_result = torch.as_tensor(
            bool(flag[0].item()), device=x_out.device, dtype=torch.bool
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
