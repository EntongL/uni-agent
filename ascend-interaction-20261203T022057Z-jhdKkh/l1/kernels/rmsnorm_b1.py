"""B1: the same residual RMSNorm split into four Triton launches.

Intermediates stay in FP32. u is the full [M, N] tile result, mean and r are
per-row scalars. This is the unfused boundary, not a change of rounding.
"""

import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, res_ptr, u_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        residual = tl.load(res_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        tl.store(u_ptr + row * N + offs, x + residual, mask=mask)


@triton.jit
def mean_kernel(u_ptr, mean_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = 0.0
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        u = tl.load(u_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        acc += tl.sum(u * u, axis=0)
    tl.store(mean_ptr + row, acc / N)


@triton.jit
def rsqrt_kernel(mean_ptr, r_ptr, eps):
    row = tl.program_id(0)
    mean = tl.load(mean_ptr + row)
    tl.store(r_ptr + row, tl.rsqrt(mean + eps))


@triton.jit
def store_kernel(u_ptr, r_ptr, w_ptr, y_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    r = tl.load(r_ptr + row)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        u = tl.load(u_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
        y = (u * r * w).to(tl.float16)
        tl.store(y_ptr + row * N + offs, y, mask=mask)


def launch(x, residual, weight, y, u, mean, scale, eps: float, block: int) -> None:
    m, n = x.shape
    num_blocks = triton.cdiv(n, block)
    grid = (m,)
    add_kernel[grid](x, residual, u, n, num_blocks, BLOCK=block)
    mean_kernel[grid](u, mean, n, num_blocks, BLOCK=block)
    rsqrt_kernel[grid](mean, scale, eps)
    store_kernel[grid](u, scale, weight, y, n, num_blocks, BLOCK=block)
