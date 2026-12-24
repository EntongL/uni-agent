import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logical_or_gemm_kernel(Xp, Wp, Bp, Biasp, Op,
                            M, N, K,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_kk = k + offs_k
        mask_k = offs_kk < K
        x_mask = mask_m[:, None] & mask_k[None, :]
        a = tl.load(Xp + offs_m[:, None] * K + offs_kk[None, :], mask=x_mask, other=0.0)
        # logical_or(a > 0, a < 1) -> 1.0 else 0.0   (matches verified F.linear path)
        a = tl.where((a > 0) | (a < 1), 1.0, 0.0)
        w_mask = mask_n[:, None] & mask_k[None, :]
        w = tl.load(Wp + offs_n[:, None] * K + offs_kk[None, :], mask=w_mask, other=0.0)
        acc += tl.dot(a, tl.trans(w))

    lin_bias = tl.load(Bp + offs_n, mask=mask_n, other=0.0)
    extra = tl.load(Biasp + offs_n, mask=mask_n, other=0.0)
    acc = acc + (lin_bias + extra)[None, :]

    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(Op + offs_m[:, None] * N + offs_n[None, :], acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()
        bias = self.bias.contiguous()

        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = 16
        BN = 32
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _logical_or_gemm_kernel[grid](
            x, w, b, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
