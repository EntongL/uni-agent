import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_gemm_kernel(A_ptr, W_ptr, B_ptr, C_ptr, M, N, K,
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
        x = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        # fused elementwise chain: x -> tanh(x) -> hardswish(tanh(x))
        xt = tl.math.tanh(x)
        xh = xt * tl.minimum(tl.maximum(xt + 3.0, 0.0), 6.0) / 6.0
        b = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(xh.to(b.dtype), tl.trans(b))
    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]
    c = acc.to(C_ptr.dtype.element_ty)
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], c,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.in_features
        W = self.linear.weight
        B = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = BN = BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _tanh_hardswish_gemm_kernel[grid](x, W, B, out, M, N, K,
                                          BM=BM, BN=BN, BK=BK)
        return out
