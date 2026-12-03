"""GEMM + bias + ReLU cells.

c selects the tile. e=0 stores the FP32 GEMM result and finishes bias, ReLU and
the FP16 cast in one vector kernel (two launches). e=1 does that epilogue inside
the GEMM kernel (one launch). Both kernels use the same dot loop, grid mapping
and mask. The vector epilogue block is fixed at 1024.
"""

from __future__ import annotations

from pathlib import Path

import triton
import triton.language as tl

VECTOR_BLOCK = 1024


@triton.jit
def gemm_store_fp32(
    a_ptr, b_ptr, acc_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    num_k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # <dot>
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
    # </dot>
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(acc_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc, mask=mask)


@triton.jit
def gemm_fused_relu(
    a_ptr, b_ptr, bias_ptr, y_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_ym, stride_yn,
    num_k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # <dot>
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
    # </dot>
    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = tl.maximum(acc + bias[None, :], 0)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc.to(tl.float16), mask=mask)


@triton.jit
def epilogue_bias_relu_cast(acc_ptr, bias_ptr, y_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc_row = acc_ptr + row * N
    y_row = y_ptr + row * N
    for step in range(num_blocks):
        offs = step * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        acc = tl.load(acc_row + offs, mask=mask, other=0.0)
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_row + offs, tl.maximum(acc + bias, 0).to(tl.float16), mask=mask)


def launch_split(a, b, bias, y, acc, tile: dict) -> None:
    """Two launches: FP32 GEMM, then one 1024-wide bias/ReLU/cast kernel."""
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk = tile["BLOCK_M"], tile["BLOCK_N"], tile["BLOCK_K"]
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    gemm_store_fp32[grid](
        a, b, acc, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), acc.stride(0), acc.stride(1),
        triton.cdiv(k, bk), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
    )
    blocks = triton.cdiv(n, VECTOR_BLOCK)
    epilogue_bias_relu_cast[(m,)](acc, bias, y, n, blocks, BLOCK=VECTOR_BLOCK)


def launch_fused(a, b, bias, y, tile: dict) -> None:
    """One launch. The epilogue is inside the GEMM kernel."""
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk = tile["BLOCK_M"], tile["BLOCK_N"], tile["BLOCK_K"]
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    gemm_fused_relu[grid](
        a, b, bias, y, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), y.stride(0), y.stride(1),
        triton.cdiv(k, bk), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
    )


def dot_loop_texts() -> tuple[str, str]:
    """Return the marked dot-loop source from both kernels. They must match."""
    text = Path(__file__).read_text()
    begin = "# " + "<dot>"
    finish = "# " + "</dot>"
    chunks = []
    cursor = 0
    while True:
        start = text.find(begin, cursor)
        if start < 0:
            break
        end = text.find(finish, start)
        chunks.append(text[start:end])
        cursor = end + 1
    if len(chunks) != 2:
        raise RuntimeError(f"expected two dot loops, found {len(chunks)}")
    return chunks[0], chunks[1]
