import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cnz_kernel(X, Y, OUT,
                    B, M, N, K, D,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    IS_INT: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    xb = X + pid_b * M * K
    yb = Y + pid_b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(xb + offs_m[:, None] * K + offs_k[None, :],
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        b = tl.load(yb + offs_k[:, None] * N + offs_n[None, :],
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)

    if IS_INT:
        nz = (acc.to(tl.int32) != 0).to(tl.int32)
    else:
        nz = (acc != 0.0).to(tl.int32)

    if D == 0:
        # per-(m,n) row count -> broadcast down the m tile
        cnt_mn = tl.sum(nz, 0)
        tile = tl.broadcast_to(cnt_mn[None, :], (BM, BN))
        tl.store(OUT + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :],
                 tile, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
    elif D == 1:
        # per-(m,n) col count -> broadcast across the n tile
        cnt_m = tl.sum(nz, 1)
        tile = tl.broadcast_to(cnt_m[:, None], (BM, BN))
        tl.store(OUT + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :],
                 tile, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
    else:
        tl.store(OUT + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :],
                 nz, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        out_shape = [B, M, N]
        D = self.dim
        if D < 0:
            D = 3 + D
        if D == 1:
            out_shape = [B, N]
        elif D == 2:
            out_shape = [B, M]
        elif D == 0:
            out_shape = [M, N]
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        if B == 0 or M == 0 or K == 0 or N == 0:
            return out

        def _next_pow2(v):
            p = 1
            while p < v:
                p *= 2
            return p

        BM = max(1, _next_pow2(M))
        BN = max(1, _next_pow2(N))
        BK = 32
        if BK > K:
            BK = _next_pow2(max(1, K))
        BK = max(1, BK)
        grid = (1, 1, B)
        IS_INT = (x.dtype in (torch.int8, torch.int16, torch.int32, torch.int64))
        _bmm_cnz_kernel[grid](x, y, out, B, M, N, K, D,
                              BM=BM, BN=BN, BK=BK, IS_INT=IS_INT)
        return out
