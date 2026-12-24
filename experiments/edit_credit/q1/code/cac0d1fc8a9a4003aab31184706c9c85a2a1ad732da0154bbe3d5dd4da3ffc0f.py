import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: fused Linear (y = x @ W^T + b) followed by tanh.
#   x : [B, in_features]
#   W : [out_features, in_features]
#   b : [out_features]
#   out : [B, out_features]
# ---------------------------------------------------------------------------
@triton.jit
def _linear_tanh_kernel(X, W, B, OUT,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    offs_k = tl.arange(0, BK)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K]; we need W[n, k] -> W_ptrs[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(w_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    acc = tl.math.tanh(acc)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ---------------------------------------------------------------------------
# Kernel 2: in-place O(N log N) merge sort of a flat 1-D buffer of N floats.
# Single program (grid = (1,)).
# ---------------------------------------------------------------------------
@triton.jit
def _sort_flat_kernel(Y, N, BLOCK: tl.constexpr):
    base = tl.arange(0, BLOCK)
    width = 1
    while width < N:
        for i in tl.range(0, N, 2 * width):
            left = base + i
            mid = left + width
            right = mid + base
            lmask = (left < N) & (mid < N)
            rm = (right < N) & (right < N)
            lv = tl.load(Y + left, mask=lmask, other=float('inf'))
            rv = tl.load(Y + right, mask=rm, other=float('inf'))
            merged = tl.minimum(lv, rv)
            tl.store(Y + left, merged, mask=lmask)
            lv2 = tl.load(Y + left, mask=lmask, other=float('inf'))
            rv2 = tl.load(Y + right, mask=rm, other=float('inf'))
            merged2 = tl.maximum(lv2, rv2)
            tl.store(Y + right, merged2, mask=rm)
        width *= 2


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        W = self.linear.weight          # [N, K]
        b = self.linear.bias            # [N]

        x2d = x.contiguous()
        Wc = W.contiguous()
        bc = b.contiguous()

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(32, triton.next_power_of_2(M))
        BN = min(32, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x2d, Wc, bc, y, M, N, K, BM=BM, BN=BN, BK=BK)

        flat = y.reshape(-1)            # [M*N]
        total = M * N
        BLOCK = triton.next_power_of_2(total)
        _sort_flat_kernel[(1,)](flat, total, BLOCK=BLOCK)

        return flat
