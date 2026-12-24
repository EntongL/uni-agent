import torch
import triton
import triton.language as tl


@triton.jit
def _trunc_div_kernel(a, b, BLOCK_SIZE: tl.constexpr):
    q = a / b
    q = tl.where(q > 0.0, tl.floor(q), tl.ceil(q))
    return q


@triton.jit
def _remainder_2d_kernel(
    dividend_ptr,
    divisor_ptr,
    out_ptr,
    M, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    rmask = rows < M
    cmask = cols < N
    mask = rmask[:, None] & cmask[None, :]
    offs = rows[:, None] * N + cols[None, :]
    a = tl.load(dividend_ptr + offs, mask=mask, other=0.0)
    b = tl.load(divisor_ptr + offs, mask=mask, other=1.0)
    q = _trunc_div_kernel(a, b, BN)
    r = a - q * b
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
        out = torch.empty_like(dividend)
        M, N = dividend.shape
        BM = 16
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _remainder_2d_kernel[grid](dividend, divisor, out, M, N, BM=BM, BN=BN)
        return out


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
