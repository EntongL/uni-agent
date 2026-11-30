"""B1: GEMM, bias, ReLU and cast as four launches.

The FP32 accumulator is stored to GM before bias. Bias, ReLU and the cast each
write their own FP32 or FP16 buffer. The tile matches B2.
"""

import triton
import triton.language as tl


@triton.jit
def gemm_kernel(
    a_ptr, b_ptr, acc_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    num_k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for step in range(num_k):
        k_left = K - step * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(acc_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc, mask=mask)


@triton.jit
def bias_kernel(acc_ptr, bias_ptr, out_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc_row = acc_ptr + row * N
    out_row = out_ptr + row * N
    for step in range(num_blocks):
        offs = step * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        acc = tl.load(acc_row + offs, mask=mask, other=0.0)
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_row + offs, acc + bias, mask=mask)


@triton.jit
def relu_kernel(in_ptr, out_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    in_row = in_ptr + row * N
    out_row = out_ptr + row * N
    for step in range(num_blocks):
        offs = step * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        acc = tl.load(in_row + offs, mask=mask, other=0.0)
        tl.store(out_row + offs, tl.maximum(acc, 0), mask=mask)


@triton.jit
def cast_kernel(in_ptr, y_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    in_row = in_ptr + row * N
    y_row = y_ptr + row * N
    for step in range(num_blocks):
        offs = step * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        acc = tl.load(in_row + offs, mask=mask, other=0.0)
        tl.store(y_row + offs, acc.to(tl.float16), mask=mask)


def launch(a, b, bias, y, acc, biased, activated, tile: dict) -> None:
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk = tile["BLOCK_M"], tile["BLOCK_N"], tile["BLOCK_K"]
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    gemm_kernel[grid](
        a, b, acc, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), acc.stride(0), acc.stride(1),
        triton.cdiv(k, bk), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
    )
    # A full 128x128 FP32 tile overflows UB in a standalone vector kernel.
    # The epilogue therefore walks each row in BLOCK-wide chunks.
    vec_block = 1024
    vec_grid = (m,)
    vec_blocks = triton.cdiv(n, vec_block)
    bias_kernel[vec_grid](acc, bias, biased, n, vec_blocks, BLOCK=vec_block)
    relu_kernel[vec_grid](biased, activated, n, vec_blocks, BLOCK=vec_block)
    cast_kernel[vec_grid](activated, y, n, vec_blocks, BLOCK=vec_block)
