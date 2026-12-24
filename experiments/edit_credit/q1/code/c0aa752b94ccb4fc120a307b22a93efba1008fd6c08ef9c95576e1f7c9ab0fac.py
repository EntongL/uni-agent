import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cnt_dim2_kernel(X, Y, OUT,
                         M, K, N,
                         BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_n = offs_n < N

    base_x = X + pid_b * M * K
    base_y = Y + pid_b * K * N

    cnt = tl.zeros((BM,), dtype=tl.int32)
    for n in range(0, N, BN):
        offs_nn = n + offs_n
        mask_nn = offs_nn < N
        ym = mask_k[:, None] & mask_nn[None, :]
        y = tl.load(base_y + offs_k[:, None] * N + offs_nn[None, :], mask=ym, other=0.0)  # [BK, BN]
        xm = mask_m[:, None] & mask_k[None, :]
        x = tl.load(base_x + offs_m[:, None] * K + offs_k[None, :], mask=xm, other=0.0)  # [BM, BK]
        # x [BM, BK] * y [BK, BN] -> [BM, BN]
        prod = tl.sum(x[:, :, None] * y[None, :, :], axis=1)  # [BM, BN]
        nz = (prod != 0) & mask_nn[None, :]
        cnt += tl.sum(nz.to(tl.int32), axis=1)

    out_offs = pid_b * M + offs_m
    tl.store(OUT + out_offs, cnt.to(tl.int64), mask=mask_m)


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
            out = torch.empty((B, M), device=x.device, dtype=torch.int64)
            BM = 1
            BK = triton.next_power_of_2(max(K, 1))
            BN = triton.next_power_of_2(max(N, 1))
            grid = (M, B)
            _bmm_cnt_dim2_kernel[grid](x, y, out, M, K, N, BM, BK, BN)
            return out
        else:
            # fallback general path: full bmm then count
            z = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
            _bmm_full_kernel[(M, N, B)](x, y, z, M, K, N, 1, 1, triton.next_power_of_2(max(K, 1)))
            return torch.count_nonzero(z, dim=dim)


@triton.jit
def _bmm_full_kernel(X, Y, OUT, M, K, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    xm = mask_k[None, :]
    x = tl.load(X + (pid_b * M + pid_m) * K + offs_k, mask=xm, other=0.0)
    ym = mask_k
    y = tl.load(Y + (pid_b * K + offs_k) * N + pid_n, mask=ym, other=0.0)
    val = tl.sum(x * y, axis=0)
    tl.store(OUT + (pid_b * M + pid_m) * N + pid_n, val)
