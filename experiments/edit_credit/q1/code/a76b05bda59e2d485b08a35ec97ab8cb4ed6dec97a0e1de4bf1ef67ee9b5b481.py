import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    q = tl.where(b == 0, 0.0, tl.floor(a / b))
    r = a - q * b
    tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _eq_kernel(x_ptr, r_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Reduce whether every element of x matches r, mirroring torch.equal.
    # out[0] = number of differing positions (int64).
    acc = tl.zeros((), dtype=tl.int64)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        r = tl.load(r_ptr + offs, mask=mask)
        diff = (x != r)
        acc += tl.sum(tl.where(mask, diff, False), 0)
    tl.store(out_ptr, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        a = self.dividend
        b = self.divisor
        out = torch.empty_like(a)
        N = a.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_kernel[grid](a, b, out, N, BLOCK_SIZE=BLOCK_SIZE)

        diff = torch.empty((1,), device=out.device, dtype=torch.int64)
        _eq_kernel[(1,)](out, self.result, diff, N, BLOCK_SIZE=BLOCK_SIZE)
        equal_result = bool(diff.item() == 0)
        return out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
