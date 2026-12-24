import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_matmul_kernel(x_ptr, y_ptr, c_ptr,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    xb = x_ptr + b * (M * K)
    yb = y_ptr + b * (K * N)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, K, BK):
        kmask = (kk + offs_k) < K
        a = tl.load(xb + offs_m[:, None] * K + (kk + offs_k)[None, :],
                    mask=mask_m[:, None] & kmask[None, :], other=0.0)
        bt = tl.load(yb + (kk + offs_k)[:, None] * N + offs_n[None, :],
                     mask=kmask[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, bt)

    cbase = c_ptr + b * (M * N)
    tl.store(cbase + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _cnt_full_kernel(c_ptr, out_ptr, M, N,
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for ii in range(0, M):
        cbase = c_ptr + ((b * M + ii) * N) + offs_n
        v = tl.load(cbase, mask=mask_n, other=0.0)
        acc += tl.sum((v != 0.0).to(tl.int32), axis=1)
    outb = out_ptr + b * (M * N)
    tl.store(outb + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _cnt_col_kernel(c_ptr, out_ptr, M, N,
                    BN: tl.constexpr):
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.int32)
    for ii in range(0, M):
        cbase = c_ptr + ((b * M + ii) * N) + offs_n
        v = tl.load(cbase, mask=mask_n, other=0.0)
        acc += tl.sum((v != 0.0).to(tl.int32))
    outb = out_ptr + b * N
    tl.store(outb + offs_n, acc, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        dev = x.device
        xdt = x.dtype
        c = torch.empty((B, M, N), device=dev, dtype=xdt)

        BM = max(1, min(64, triton.next_power_of_2(M)))
        BN = max(1, min(64, triton.next_power_of_2(N)))
        BK = max(1, min(64, triton.next_power_of_2(K)))
        grid_mm = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_matmul_kernel[grid_mm](x, y, c, M, N, K, BM=BM, BN=BN, BK=BK)

        d = self.dim
        if d == 2:
            out = torch.empty((B, N), device=dev, dtype=torch.int64)
            BNc = max(1, min(64, triton.next_power_of_2(N)))
            _cnt_col_kernel[(triton.cdiv(N, BNc), B)](c, out, M, N, BN=BNc)
        else:
            out = torch.empty((B, M, N), device=dev, dtype=torch.int64)
            BMc = max(1, min(64, triton.next_power_of_2(M)))
            BNc = max(1, min(64, triton.next_power_of_2(N)))
            _cnt_full_kernel[(triton.cdiv(M, BMc), triton.cdiv(N, BNc), B)](
                c, out, M, N, BM=BMc, BN=BNc)
        return out
