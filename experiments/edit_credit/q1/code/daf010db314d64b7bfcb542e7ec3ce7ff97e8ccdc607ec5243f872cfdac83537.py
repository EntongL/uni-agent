import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _linear_relu_fused(Xp, Wp, Bp, Op,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    off_m = pid_m * BM + tl.arange(0, BM)
    off_n = pid_n * BN + tl.arange(0, BN)
    off_k = tl.arange(0, BK)

    m_valid = off_m < M
    n_valid = off_n < N

    # Pointer setup
    # X: (M, K) contiguous. X[m, k] = Xp[m*K + k]
    x_ptrs = Xp + off_m[:, None] * K + off_k[None, :]
    # W: (N, K) contiguous. W[n, k] = Wp[n*K + k]
    # For tl.dot we need A:(BM,BK) * B:(BK,BN)
    # B_tile[k, n] = W[n, k] = Wp[n*K + k]
    w_ptrs = Wp + off_n[None, :] * K + off_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    k_steps = tl.cdiv(K, BK)
    for step in tl.range(0, k_steps):
        k_abs = step * BK + off_k
        k_ok = k_abs < K
        x_mask = m_valid[:, None] & k_ok[None, :]
        w_mask = k_ok[:, None] & n_valid[None, :]
        a_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        b_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(a_tile, b_tile)
        x_ptrs += BK
        w_ptrs += BK

    # bias
    b_mask = n_valid
    b_val = tl.load(Bp + off_n, mask=b_mask, other=0.0)
    acc += b_val[None, :]

    # ReLU activation on accumulated GEMM+bias result
    relu_out = tl.where(acc > 0.0, acc, 0.0)

    o_ptrs = Op + off_m[:, None] * N + off_n[None, :]
    o_mask = m_valid[:, None] & n_valid[None, :]
    tl.store(o_ptrs, relu_out, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias)
        self._N = out_features
        self._K = in_features
        self._has_b = bool(bias)

    def forward(self, x):
        x_in = x.contiguous()
        M = x_in.shape[0]
        K = self._K
        N = self._N
        wt = self.linear.weight  # (N, K)
        bt = self.linear.bias if self._has_b else wt  # dummy ptr if no bias

        y = torch.empty((M, N), device=x_in.device, dtype=torch.float32)

        BM = 16
        BN = 64
        BK = 64
        if K < BK:
            BK = max(triton.next_power_of_2(K), 16)
        if N < BN:
            BN = max(triton.next_power_of_2(N), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_relu_fused[grid](x_in, wt, bt, y, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return y
