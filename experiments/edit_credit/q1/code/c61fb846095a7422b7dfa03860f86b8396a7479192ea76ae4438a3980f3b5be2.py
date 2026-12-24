import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_gemm_kernel(X, W, C, M, N, K,
                            BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr):
    # C[m, n] = expm1(silu( sum_k X[m, k] * W[n, k] ))
    # W is nn.Linear weight (N, K), contiguous row-major, K contiguous.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in tl.static_range(K):
        xk = tl.load(X + offs_m * K + k).to(tl.float32)          # (M,)
        wk = tl.load(W + offs_n * K + k).to(tl.float32)          # (N,)
        acc += xk[:, None] * wk[None, :]                          # (M, N) fp32

    h = acc * tl.sigmoid(acc)
    h = tl.exp(h) - 1.0
    h = h.to(C.dtype.element_ty)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + offs_cm[:, None] * N + offs_cn[None, :]
    tl.store(c_ptrs, h)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        K = self.in_features
        M, _ = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BM = BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_expm1_gemm_kernel[grid](x, w, out, M, N, K,
                                      BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN)
        return out
