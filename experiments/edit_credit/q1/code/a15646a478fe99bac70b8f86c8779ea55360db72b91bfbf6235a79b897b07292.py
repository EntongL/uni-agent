import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cnt_dim2_kernel(X, Y, OUT,
                         M, K, N,
                         BK: tl.constexpr, BN: tl.constexpr):
    # one program per (m, b); reduce dot over K, count nonzero over N
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)
    mask_k = offs_k < K
    mask_n = offs_n < N
    base_x = X + pid_b * M * K
    base_y = Y + pid_b * K * N
    cnt = tl.zeros((), dtype=tl.int32)
    for n in range(0, N, BN):
        offs_nn = n + offs_n
        mask_nn = offs_nn < N
        ym = mask_k[:, None] & mask_nn[None, :]
        y = tl.load(base_y + offs_k[:, None] * N + offs_nn[None, :], mask=ym, other=0.0)  # [BK, BN]
        x = tl.load(base_x + pid_m * K + offs_k, mask=mask_k, other=0.0)  # [BK]
        prod = tl.sum(x[:, None] * y, axis=0)  # [BN]
        nz = (prod != 0) & mask_nn
        cnt += tl.sum(nz.to(tl.int32))
    tl.store(OUT + pid_b * M + pid_m, cnt.to(tl.int64))


@triton.jit
def _bmm_cnt_dim1_kernel(X, Y, OUT,
                         M, K, N,
                         BK: tl.constexpr):
    # one program per (n, b); count nonzero over M
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    base_x = X + pid_b * M * K
    base_y = Y + pid_b * K * N
    y = tl.load(base_y + offs_k * N + pid_n, mask=mask_k, other=0.0)  # [BK]
    cnt = tl.zeros((), dtype=tl.int32)
    for m in range(0, M):
        x = tl.load(base_x + m * K + offs_k, mask=mask_k, other=0.0)  # [BK]
        val = tl.sum(x * y)
        cnt += (val != 0).to(tl.int32)
    tl.store(OUT + pid_b * N + pid_n, cnt.to(tl.int64))


@triton.jit
def _bmm_cnt_dim0_kernel(X, Y, OUT, M, K, N, BK: tl.constexpr):
    # one program per (m, n, b); atomic accumulate over b
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    base_x = X + pid_b * M * K
    base_y = Y + pid_b * K * N
    x = tl.load(base_x + pid_m * K + offs_k, mask=mask_k, other=0.0)  # [BK]
    y = tl.load(base_y + offs_k * N + pid_n, mask=mask_k, other=0.0)  # [BK]
    val = tl.sum(x * y)
    nz = (val != 0).to(tl.int64)
    tl.atomic_add(OUT + pid_m * N + pid_n, nz)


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

        BK = triton.next_power_of_2(max(K, 1))
        BN = triton.next_power_of_2(max(N, 1))

        if dim == 2:
            out = torch.empty((B, M), device=x.device, dtype=torch.int64)
            _bmm_cnt_dim2_kernel[(M, B)](x, y, out, M, K, N, BK, BN)
            return out
        elif dim == 1:
            out = torch.empty((B, N), device=x.device, dtype=torch.int64)
            _bmm_cnt_dim1_kernel[(N, B)](x, y, out, M, K, N, BK)
            return out
        else:
            out = torch.zeros((M, N), device=x.device, dtype=torch.int64)
            _bmm_cnt_dim0_kernel[(M, N, B)](x, y, out, M, K, N, BK)
            return out
