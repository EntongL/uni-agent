import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_glu(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # X: (M, K) row-major
    # W: (2N, K) row-major  (nn.Linear weight)
    # B: (2N,)
    # Out: (M, N)
    # Compute: lin = X @ W^T + B  =>  (M, 2N)
    # GLU: out[:,i] = lin[:,i] * sigmoid(lin[:,i+N])

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # X tile: (BM, BK)
    x_base = X_ptr + rm[:, None] * K + rk[None, :]
    # W^T tile for first half: W[n, k] -> we need (BK, BN) tile
    # W is (2N, K) row major, W[n,k] at W_ptr + n*K + k
    # For dot(X(BM,BK), Wt(BK,BN)): Wt[k, n] = W[n, k] = *(W_ptr + n*K + k)
    # So Wt tile pointer: W_ptr + rn[None,:]*K + rk[:,None]  gives (BK, BN)
    w1_base = W_ptr + rn[None, :] * K + rk[:, None]   # (BK, BN) first half rows 0..N-1
    w2_base = W_ptr + (rn[None, :] + N) * K + rk[:, None]  # (BK, BN) second half rows N..2N-1

    acc1 = tl.zeros((BM, BN), dtype=torch.float32)
    acc2 = tl.zeros((BM, BN), dtype=torch.float32)

    for _k in range(0, K, BK):
        a = tl.load(x_base)                   # (BM, BK)
        b1 = tl.load(w1_base)                 # (BK, BN)
        b2 = tl.load(w2_base)                 # (BK, BN)
        acc1 = tl.dot(a, b1, acc1)
        acc2 = tl.dot(a, b2, acc2)
        x_base += BK
        w1_base += BK  # advance rk by BK: since rk is first dim with stride 1 in pointer expr
        w2_base += BK

    # biases
    bn1 = tl.load(B_ptr + rn)       # (BN,)
    bn2 = tl.load(B_ptr + rn + N)   # (BN,)
    acc1 = acc1 + bn1[None, :].to(acc1.dtype)
    acc2 = acc2 + bn2[None, :].to(acc2.dtype)

    # GLU: first * sigmoid(second)
    res = acc1 * tl.sigmoid(acc2)
    res = res.to(Out_ptr.dtype.element_ty)

    out_ptrs = Out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = nn.Linear(input_features, 2 * output_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features // 2
        W = self.linear.weight   # (2N, K)
        B = self.linear.bias     # (2N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_glu[grid](x, W, B, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
