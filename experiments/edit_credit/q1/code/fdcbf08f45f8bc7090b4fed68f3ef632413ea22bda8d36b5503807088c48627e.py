import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(Xp, Wp, Cp, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[M, N] = X[M, K] @ W[N, K]^T  (row-major, contiguous, masked store)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(Xp + rm[:, None] * K + (rk[None, :] + k0))
        b = tl.load(Wp + rn[:, None] * K + (rk[None, :] + k0))
        acc += tl.dot(a, tl.trans(b))
    tl.store(Cp + rm[:, None] * N + rn[None, :], acc.to(Cp.dtype.element_ty),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        X = input_tensor.contiguous()
        W = self.weight.contiguous()
        M = X.shape[0]
        K = X.shape[1]
        N = W.shape[0]
        C = torch.empty((M, N), device=X.device, dtype=X.dtype)
        _mm_kernel[(triton.cdiv(M, 64), triton.cdiv(N, 64))](X, W, C, M, N, K, BM=64, BN=64, BK=32)
        return C
