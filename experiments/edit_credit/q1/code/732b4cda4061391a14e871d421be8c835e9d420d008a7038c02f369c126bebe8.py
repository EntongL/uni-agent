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
def _cnt_n_axis2_kernel(c_ptr, out_ptr, N, BM: tl.constexpr):
    # count_nonzero over last (N) axis; one program per row of C (row index p, row stride N)
    p = tl.program_id(0)
    acc = tl.zeros((BM,), dtype=tl.int32)
    for j0 in range(0, N, BM):
        offs = j0 + tl.arange(0, BM)
        nmask = offs < N
        vals = tl.load(c_ptr + p * N + offs, mask=nmask, other=0.0)
        acc += (vals != 0.0).to(tl.int32)
    cnt = tl.sum(acc)
    tl.store(out_ptr + p, cnt.to(tl.int64))


@triton.jit
def _cnt_k_axis1_kernel(c_ptr, out_ptr, M, BM: tl.constexpr):
    # count_nonzero over middle (M) axis; C[b,k,m], out[b,k] = sum_m (C[b,k,m]!=0)
    b = tl.program_id(0)
    k = tl.program_id(1)
    base = b * (M * M) + k * M
    acc = tl.zeros((BM,), dtype=tl.int32)
    for m0 in range(0, M, BM):
        offs = m0 + tl.arange(0, BM)
        mmask = offs < M
        vals = tl.load(c_ptr + base + offs, mask=mmask, other=0.0)
        acc += (vals != 0.0).to(tl.int32)
    cnt = tl.sum(acc)
    tl.store(out_ptr + b * M + k, cnt.to(tl.int64))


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
        dim = self.dim
        if dim is None:
            dim = 2
        if isinstance(dim, torch.Tensor):
            dim = int(dim.item())
        dim = int(dim)
        if dim < 0:
            dim += 3

        if dim == 1:
            # C[b, k, m] = x[b]^T @ y[b] (M,K2)x(K2,M); count over middle axis m -> (B, K2)
            C = torch.empty((B, M, M), device=dev, dtype=xdt)
            BM = max(1, min(64, triton.next_power_of_2(M)))
            BN = max(1, min(64, triton.next_power_of_2(M)))
            BK = max(1, min(64, triton.next_power_of_2(K2)))
            _bmm_matmul_kernel[(triton.cdiv(M, BM), triton.cdiv(M, BN), B)](
                x, y, C, M, M, K2, BM=BM, BN=BN, BK=BK)
            out = torch.empty((B, M), device=dev, dtype=torch.int64)
            BMr = max(1, min(32, triton.next_power_of_2(max(1, M))))
            _cnt_k_axis1_kernel[(B, M)](C, out, M, BM=BMr)
            return out

        # dim in {0, 2}: C[b, m, n] = x[b] @ y[b]^T (M,K)x(K,N); count over last (N) axis -> (B, M)
        C = torch.empty((B, M, N), device=dev, dtype=xdt)
        BM = max(1, min(64, triton.next_power_of_2(M)))
        BN = max(1, min(64, triton.next_power_of_2(N)))
        BK = max(1, min(64, triton.next_power_of_2(K)))
        _bmm_matmul_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN), B)](
            x, y, C, M, N, K, BM=BM, BN=BN, BK=BK)
        out = torch.empty((B, M), device=dev, dtype=torch.int64)
        BMr = max(1, min(32, triton.next_power_of_2(max(1, N))))
        _cnt_n_axis2_kernel[(B * M,)](C, out, N, BM=BMr)
        return out
