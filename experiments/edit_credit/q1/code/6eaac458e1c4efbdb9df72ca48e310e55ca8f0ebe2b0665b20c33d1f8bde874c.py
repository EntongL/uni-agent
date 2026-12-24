import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_countnz_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, N, K,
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

    x_ptrs = x_ptr + pid_b * M * K + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = y_ptr + pid_b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(y_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * N

    nz = (acc != 0.0).to(tl.float32)
    if COUNT_M:
        res = tl.sum(nz, axis=0)  # (BN,)
        optr = out_ptr + pid_b * M + offs_n
        tl.store(optr, res, mask=offs_n < N)
    else:
        res = tl.sum(nz, axis=1)  # (BM,)
        optr = out_ptr + pid_b * N + offs_m
        tl.store(optr, res, mask=offs_m < M)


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
        # dim==2 reduces the N axis (count_n path); dim==0 reduces the M axis.
        if dim == 2:
            out = torch.empty((B, M), device=x.device, dtype=torch.float32)
            count_m = False
        else:
            out = torch.empty((B, N), device=x.device, dtype=torch.float32)
            count_m = True

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 64)
        BK = min(_next_pow2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_countnz_kernel[grid](
            x, y, out, B, M, N, K,
            BM=BM, BN=BN, BK=BK,
            COUNT_M=count_m,
        )
        return out
