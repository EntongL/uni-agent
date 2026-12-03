"""Two launches: FP32 GEMM, then a 1024-wide residual add and FP16 cast."""
import torch
import triton
import triton.language as tl

VECTOR_BLOCK = 1024


@triton.jit
def gemm_store_fp32(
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
def epilogue_residual(acc_ptr, res_ptr, y_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    for step in range(num_blocks):
        offs = step * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        acc = tl.load(acc_ptr + row * N + offs, mask=mask, other=0.0)
        res = tl.load(res_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * N + offs, (acc + res).to(tl.float16), mask=mask)


def run(a, b, residual, y, acc, tile):
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk = tile["BLOCK_M"], tile["BLOCK_N"], tile["BLOCK_K"]
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    gemm_store_fp32[grid](
        a, b, acc, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), acc.stride(0), acc.stride(1),
        triton.cdiv(k, bk), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
    )
    epilogue_residual[(m,)](acc, residual, y, n, triton.cdiv(n, VECTOR_BLOCK), BLOCK=VECTOR_BLOCK)


class ModelNew(torch.nn.Module):
    def forward(self, a, b, residual):
        m, k = a.shape
        n = b.shape[1]
        acc = torch.empty((m, n), dtype=torch.float32, device=a.device)
        y = torch.empty((m, n), dtype=torch.float16, device=a.device)
        run(a, b, residual, y, acc, {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64})
        return y
