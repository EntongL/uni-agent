import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Real Triton kernels implementing torch.remainder (elementwise, sign-aware)
# plus a small OR-reduce kernel for the all-equal comparison.
#
# Semantics of torch.remainder(a, b):
#   f = floor(a / b);  out = a - f * b
#   i.e. the result always carries the sign of the divisor b (floor remainder).
#
# torch.equal(x, r): True iff x.shape == r.shape and every element is identical.
# ---------------------------------------------------------------------------

# Remainder elementwise kernel: 2D grid of (row-tile, col-tile) programs.
@triton.jit
def _remainder_kernel(
    dividend_ptr, divisor_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    dptr = dividend_ptr + rm[:, None] * N + rn[None, :]
    sdiv = divisor_ptr + rm[:, None] * N + rn[None, :]

    a = tl.load(dptr)
    b = tl.load(sdiv)

    q = tl.floor(a / b)
    r = a - q * b

    optr = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(optr, r)


# OR-reduce kernel: out = any(|a - b| != 0)  (True => NOT equal).
# Single program (grid (1,)) loops over the full row-major tensor in tiles.
@triton.jit
def _anydiff_kernel(
    a_ptr, b_ptr, out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    has_diff = tl.zeros((BLOCK,), dtype=tl.int1)
    for start in tl.range(0, total, BLOCK):
        idx = start + off
        mask = idx < total
        x = tl.load(a_ptr + idx, mask=mask)
        y = tl.load(b_ptr + idx, mask=mask)
        d = (x - y) != 0
        has_diff = tl.where(mask, has_diff | d, has_diff)
    flag = tl.max(has_diff.to(tl.int8))
    tl.store(out_ptr, flag)


def _remainder(a, b):
    M, N = a.shape
    BM = 32
    BN = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    out = torch.empty_like(a)
    _remainder_kernel[grid](a, b, out, M, N, BLOCK_M=BM, BLOCK_N=BN)
    return out


def _equal_scalar(x, r):
    if x.shape != r.shape:
        return False
    total = x.numel()
    flag = torch.zeros(1, dtype=torch.int8, device=x.device)
    BLOCK = 1024
    _anydiff_kernel[(1,)](x, r, flag, total, BLOCK=BLOCK)
    return bool(flag.item() == 0)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        x_rem = _remainder(self.dividend, self.divisor)
        equal_result = _equal_scalar(x_rem, self.result)
        return x_rem, equal_result
