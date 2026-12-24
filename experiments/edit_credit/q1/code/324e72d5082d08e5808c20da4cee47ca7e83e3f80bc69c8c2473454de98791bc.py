import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        # x is [M, K]; clamp twice (idempotent) into [0,1]
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :])
        x_tile = tl.maximum(tl.minimum(x_tile, 1.0), 0.0)
        # W is [N, K]; need W^T tile [BK, BN] -> gather W[n, k]
        w_tile = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None])
        acc = tl.dot(x_tile, w_tile, acc)

    # bias [N]
    b_tile = tl.load(b_ptr + offs_n)
    acc = acc + b_tile[None, :]

    out_tile = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_tile, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self._out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK,
        )
        return out
