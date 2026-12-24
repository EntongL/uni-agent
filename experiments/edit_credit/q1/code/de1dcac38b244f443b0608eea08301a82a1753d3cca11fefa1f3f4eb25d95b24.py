import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_transpose_kernel(X, W, C,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # C[m, n] = sum_k X[m, k] * W[n, k]
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k in range(0, K, BK):
        x_ptrs = X + rm[:, None] * K + (k + rk)[None, :]
        w_ptrs = W + rn[:, None] * K + (k + rk)[None, :]
        x = tl.load(x_ptrs, mask=(rm < M)[:, None] & ((k + rk) < K)[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=(rn < N)[:, None] & ((k + rk) < K)[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc, mask=(rm < M)[:, None] & (rn < N)[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        x = input_tensor
        w = self.weight
        M = x.shape[0]
        K = x.shape[1]
        N = w.shape[0]

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        pm = triton.next_power_of_2(M)
        pn = triton.next_power_of_2(N)
        pk = triton.next_power_of_2(K)
        BM = pm if pm <= 128 else 128
        BN = pn if pn <= 128 else 128
        BK = pk if pk <= 64 else 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_transpose_kernel[grid](x, w, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
