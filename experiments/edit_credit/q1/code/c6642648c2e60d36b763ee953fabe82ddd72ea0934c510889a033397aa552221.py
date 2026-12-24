import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hardswish_linear_kernel(X, W, B, C, M, N, K,
                                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        # apply elementwise chain: tanh -> hardswish(x) = x * relu6(x + 3) / 6
        a = tl.math.tanh(a)
        a = a * tl.minimum(tl.maximum(a + 3.0, 0.0), 6.0) / 6.0
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(a, tl.trans(w))
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]
    c = acc.to(C.dtype.element_ty)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], c,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        W = self.linear.weight
        B = self.linear.bias
        N = W.shape[0]
        C = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_tanh_hardswish_linear_kernel[grid](x, W, B, C, M, N, K,
                                                  BM=BM, BN=BN, BK=BK)
        return C
