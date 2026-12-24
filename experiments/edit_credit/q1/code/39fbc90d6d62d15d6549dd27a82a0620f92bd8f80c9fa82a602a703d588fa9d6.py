import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_countnz_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    COUNT_M: tl.constexpr, COUNT_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + pid_b * M * K + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = y_ptr + pid_b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(y_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * N

    # acc: (BM, BN)
    nz = (acc != 0.0).to(tl.int32)
    if COUNT_M:
        res = tl.sum(nz, axis=0)  # (BN,)
        optr = out_ptr + pid_b * M + offs_n
        omask = offs_n < N
        tl.store(optr, res, mask=omask)
    else:
        res = tl.sum(nz, axis=1)  # (BM,)
        optr = out_ptr + pid_b * N + offs_m
        omask = offs_m < M
        tl.store(optr, res, mask=omask)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        dim = self.dim

        if dim < 0:
            dim += 3

        count_m = (dim == 0)
        count_n = (dim == 2)

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 64)
        BK = min(_next_pow2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        if count_m:
            out = torch.empty((B, N), device=x.device, dtype=torch.int64)
        elif count_n:
            out = torch.empty((B, M), device=x.device, dtype=torch.int64)
        else:
            out = torch.empty((B,), device=x.device, dtype=torch.int64)

        if count_m or count_n:
            _bmm_countnz_kernel[grid](
                x, y, out, B, M, N, K,
                BM=BM, BN=BN, BK=BK,
                COUNT_M=count_m, COUNT_N=count_n,
            )
        else:
            # dim == 1: count nonzeros along M within each tile (M <= BM)
            _bmm_countnz_m_kernel[grid](
                x, y, out, B, M, N, K,
                BM=BM, BN=BN, BK=BK,
            )
        return out


@triton.jit
def _bmm_countnz_m_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_n = offs_n < N
    x_ptrs = x_ptr + pid_b * M * K + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = y_ptr + pid_b * K * N + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=(offs_k[None, :] < K), other=0.0)
        b = tl.load(y_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * N
    nz = (acc != 0.0).to(tl.int32)
    res = tl.sum(nz, axis=0)  # (BN,)
    optr = out_ptr + pid_b * N + offs_n
    tl.store(optr, res, mask=mask_n)
