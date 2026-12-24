import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_countnz_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    COUNT_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # x[b] is (M, K); y[b] is (K, N); bmm[b] = x[b] @ y[b] is (M, N)
    x_ptrs = x_ptr + pid_b * M * K + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = y_ptr + pid_b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(y_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * N

    # count nonzero entries in this (BM, BN) tile of the bmm result
    nz = (acc != 0.0).to(tl.int32)
    if COUNT_M:
        # reduce over M axis -> per-N count, output shape (B, N): flat idx b*N + n
        res = tl.sum(nz, axis=0)  # (BN,)
        optr = out_ptr + pid_b * N + offs_n
        tl.store(optr, res.to(tl.int64), mask=mask_n)
    else:
        # reduce over N axis -> per-M count, output shape (B, M): flat idx b*M + m
        res = tl.sum(nz, axis=1)  # (BM,)
        optr = out_ptr + pid_b * M + offs_m
        tl.store(optr, res.to(tl.int64), mask=mask_m)


def _next_pow2(v):
    if v <= 1:
        return 1
    e = 1
    while e < v:
        e <<= 1
    return e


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

        if dim == 2:
            # reduce over last dim N -> output (B, M)
            out = torch.empty((B, M), device=x.device, dtype=torch.int64)
            count_m = False
        else:
            # reduce over dim M -> output (B, N)
            out = torch.empty((B, N), device=x.device, dtype=torch.int64)
            count_m = True

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_countnz_kernel[grid](
            x, y, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
            COUNT_M=count_m,
        )
        return out
