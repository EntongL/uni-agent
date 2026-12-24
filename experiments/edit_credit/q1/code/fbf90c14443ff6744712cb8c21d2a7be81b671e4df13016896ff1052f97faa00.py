import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_glu_kernel(X, W, B, OUT,
                       N, M, K, half,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Fused: proj = X @ W^T + bias   (N,M) @ (K,M) -> (N,M)   then   GLU(dim=1) -> (N, M//2).
    # proj[m, n] = sum_k X[m, k] * W[k, n] + bias[n];  out[m, n] = proj[m, n] * sigmoid(proj[m, n + half]).
    # All arithmetic stays in float32 (input dtype) so the NPU backend never emits an
    # unsupported float_to_double cast.  M == 2*half.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < N
    mask_n = offs_n < half

    acc_a = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k0 = k0 + offs_k
        mask_k = offs_k0 < K
        x_ptrs = X + offs_m[:, None] * K + offs_k0[None, :]
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # W is (K, M); proj[m, n] = sum_k x[m, k] * W[k, n].  W^T tile: W[k0+j, n] -> (K,N).
        wa_ptrs = W + offs_k0[:, None] * M + offs_n[None, :]
        wb_ptrs = W + offs_k0[:, None] * M + (offs_n[None, :] + half)
        wa = tl.load(wa_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        wb = tl.load(wb_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc_a += tl.dot(x, wa)
        acc_b += tl.dot(x, wb)

    bias_a = tl.load(B + offs_n, mask=mask_n, other=0.0)
    bias_b = tl.load(B + offs_n + half, mask=mask_n, other=0.0)

    proj_a = acc_a + bias_a[None, :]
    proj_b = acc_b + bias_b[None, :]
    res = proj_a * tl.sigmoid(proj_b)

    out_ptrs = OUT + offs_m[:, None] * half + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        N, K = x.shape                       # (batch, in_features)
        W = self.params["weight"].to(x.device)          # (K, M)
        B = self.params["bias"].reshape(-1).to(x.device)  # (M,)
        M = W.shape[1]
        half = M // 2
        out = torch.empty(N, half, device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(half, BLOCK_N))
        _linear_glu_kernel[grid](x, W, B, out, N, M, K, half,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
