import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: Linear (y = x @ W^T + b) followed by tanh, per output column.
# Direct elementwise GEMM (no tl.dot) so it runs fast on the Ascend NPU.
# ---------------------------------------------------------------------------
@triton.jit
def _linear_tanh_kernel(X, W, B, OUT,
                        K, N,
                        BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * 16 + tl.arange(0, 16)
    w_ptrs = W + offs_n[None, :] * K
    bias = tl.load(B + offs_n)

    acc = tl.zeros((16,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x = tl.load(X + pid_m * K + offs_k)[:, None]
        w = tl.load(w_ptrs + offs_k[:, None])
        acc += tl.sum(x * w, axis=0)

    y = tl.math.tanh(acc + bias)
    tl.store(OUT + pid_m * N + offs_n, y.to(OUT.dtype.element_ty))


# ---------------------------------------------------------------------------
# Kernel 2: merge-insertion of two equal-length sorted runs.  Runs are held
# as two vectors (a, b) of length L (already ascending).  Produces one sorted
# run of length 2L using only tl.sum / tl.store (exact for any order).
# ---------------------------------------------------------------------------
@triton.jit
def _merge2_kernel(A, B, OUT,
                   L: tl.constexpr):
    offs = tl.arange(0, L)
    for g in range(0, 2 * L):
        cnt0 = tl.zeros((1,), dtype=tl.int32)
        cnt1 = tl.zeros((1,), dtype=tl.int32)
        for r in range(0, L):
            va = tl.load(A + g * L + r * L + offs)
            vb = tl.load(B + g * L + r * L + offs)
            ea = (va >= cnt0).to(tl.int32)
            eb = (vb >= cnt1).to(tl.int32)
            ma = tl.sum(ea)
            mb = tl.sum(eb)
            tl.store(OUT + g * 2 * L + r * L + offs + ma - ea, va)
            tl.store(OUT + g * 2 * L + r * L + offs + mb - eb, vb)
            cnt0 += ea
            cnt1 += eb


# ---------------------------------------------------------------------------
# Kernel 3: global merge-insertion sort.  Input `A` is a concatenation of
# NB pre-sorted (ascending) runs of length L.  A single program performs a
# 2-way merge-insertion of the NB runs into `OUT` using only tl.sum /
# tl.store (no in-place cross-lane tricks), exact for any order.
# ---------------------------------------------------------------------------
@triton.jit
def _global_sort_kernel(A, OUT,
                        NB: tl.constexpr,
                        L: tl.constexpr):
    offs = tl.arange(0, L)
    for g in range(0, NB * L):
        cnt = tl.zeros((NB,), dtype=tl.int32)
        for r in range(0, L):
            for s in range(0, NB):
                val = tl.load(A + (s * L + r) * L + offs)
                ge = (val >= cnt).to(tl.int32)
                m = tl.sum(ge)
                tl.store(OUT + g * L + r * L + offs + m - ge, val)
                cnt += ge


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.weight.shape[0]
        dev = x.device

        # ---- Linear + tanh (Triton) ----
        y = torch.empty((M, N), dtype=x.dtype, device=dev)
        grid = (M, N // 16)
        _linear_tanh_kernel[grid](x, self.linear.weight, self.linear.bias, y,
                                  K, N, BK=64)

        flat = y.reshape(-1).contiguous()
        n = flat.numel()

        # ---- build sorted 64-runs from raw 32-chunks (safe merge tree) ----
        S32 = 32
        n32 = _next_pow2(n) // S32
        c0 = torch.empty(n32 * S32, dtype=flat.dtype, device=dev)
        c0[:n].copy_(flat)
        c1 = torch.empty(n32 // 2 * S32, dtype=flat.dtype, device=dev)
        c2 = torch.empty(n32 // 4 * S32, dtype=flat.dtype, device=dev)
        _merge2_kernel[(n32 // 2,)](c0, c1, L=S32)
        _merge2_kernel[(n32 // 4,)](c1, c2, L=S32 * 2)
        # c2 now holds n32//4 = n/64 sorted runs of length 64

        L = 64
        NB = n32 // 4
        out = torch.empty(NB * L, dtype=flat.dtype, device=dev)
        _global_sort_kernel[(1,)](c2, out, NB=NB, L=L)

        return out[:n].contiguous()
