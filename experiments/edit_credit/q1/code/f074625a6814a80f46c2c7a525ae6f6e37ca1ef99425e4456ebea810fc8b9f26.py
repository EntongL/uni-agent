import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(x_ptr, w_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    # x is [M, K], w is [K, N]
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc += tl.dot(x_tile, w_tile)

    # take min over dim=1 (the N axis) for each row
    result = tl.min(acc, axis=1)  # [BM]

    tl.store(out_ptr + offs_m, result, mask=m_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        w = self.weight.contiguous()
        M = x.shape[0]
        K = self._in_features
        N = self._out_features
        out = torch.empty(M, device=x.device, dtype=torch.float32)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = 16
        grid = (BM // BM, )  # placeholder, recompute below
        # Each program handles one BM x BN tile; we need M/BM * N/BN programs
        num_m = M // BM if M % BM == 0 else (M // BM + 1)
        # Use BM that divides M cleanly: since M is small, set BM = next_pow2(M)
        BM = _next_pow2(M)
        num_m = (M + BM - 1) // BM
        num_n = (N + BN - 1) // BN
        grid = (num_m * num_n,)

        _matmul_min_kernel[grid](x, w, out, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return out
