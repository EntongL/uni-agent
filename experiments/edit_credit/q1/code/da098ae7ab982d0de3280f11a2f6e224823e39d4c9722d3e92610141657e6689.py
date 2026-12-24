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
# Kernel 2: in-place bitonic sort of one 4096-wide uint32 word (32-bit words
# in ascending order).  Used to sort the top 10 bits of each element's key.
# ---------------------------------------------------------------------------
@triton.jit
def _sort32_kernel(V,
                   NW: tl.constexpr,
                   NLOG: tl.constexpr):
    offs = tl.arange(0, NW)
    key = tl.load(V + offs)

    for i in tl.static_range(NLOG - 1, -1, -1):
        j = i - 1
        hi = (key >> (i * NW)) & ((1 << NW) - 1)
        lo = (key >> (j * NW)) & ((1 << NW) - 1)
        cmp = (hi > lo).to(tl.int32)
        lo_new = lo + cmp
        hi_new = hi - cmp
        key = (key & ~(((1 << NW) - 1) << (i * NW))) | (hi_new << (i * NW))
        key = (key & ~(((1 << NW) - 1) << (j * NW))) | (lo_new << (j * NW))

    for k in tl.static_range(1, NLOG + 1):
        kk = 1 << k
        kk2 = kk << 1
        j = (offs >> k) & 1
        for i in tl.static_range(k - 1, -1, -1):
            jj = kk2 >> (i + 1)
            hi = (key >> (i * NW)) & ((1 << NW) - 1)
            lo = (key >> ((i + k) * NW)) & ((1 << NW) - 1)
            cmp = (hi > lo).to(tl.int32)
            lo_new = lo + cmp
            hi_new = hi - cmp
            key = (key & ~(((1 << NW) - 1) << (i * NW))) | (lo_new << (i * NW))
            key = (key & ~(((1 << NW) - 1) << ((i + k) * NW))) | (hi_new << ((i + k) * NW))
            idx = offs + j * jj
            idx_lo = tl.where(idx < jj, idx + jj, idx - jj)
            tmp = tl.load(V + idx_lo)
            tl.store(V + idx, tmp)

    tl.store(V + offs, key)


# ---------------------------------------------------------------------------
# Kernel 3: one radix pass.  For each of 4096 buckets (low 12 bits) of
# `src` (which is already sorted by high 10 bits), sort the elements by their
# next 10 bits (bits 12..21) and write them into `dst` at the global
# position given by the exclusive prefix-sum of the bucket sizes.
# ---------------------------------------------------------------------------
@triton.jit
def _radix_pass_kernel(SRC, DST, CNT, OFFS,
                       NB: tl.constexpr,
                       B: tl.constexpr,
                       S: tl.constexpr,
                       SHIFT: tl.constexpr):
    offs = tl.arange(0, S)
    cnt = tl.load(CNT + offs)
    cum = tl.cumsum(cnt)
    base = cum - cnt

    key = tl.load(SRC + offs * NB + tl.arange(0, NB))
    sub = ((key >> SHIFT) & 0x3FF).to(tl.int32)

    acc = tl.zeros((S,), dtype=tl.int32)
    for j in tl.static_range(B):
        m = (sub == j).to(tl.int32)
        acc += m
        tl.store(DST + base + offs * NB + tl.arange(0, NB) + acc - m, key)

    tl.store(OFFS + offs, base + acc)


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

        # ---- global sort (Triton) ----
        NB = 4096
        S = 4096
        B = 1024
        nblock = _next_pow2(n) // NB

        src = torch.empty(nblock * NB, dtype=flat.dtype, device=dev)
        src[:n].copy_(flat)
        _sort32_kernel[(1,)](src, NW=4096, NLOG=12)

        cnt = torch.empty(S, dtype=torch.int32, device=dev)
        offs = torch.empty(S, dtype=torch.int32, device=dev)
        _radix_pass_kernel[(1,)](src, src, cnt, offs, NB=4096, B=1024,
                                 S=4096, SHIFT=12)
        _radix_pass_kernel[(1,)](src, src, cnt, offs, NB=4096, B=1024,
                                 S=4096, SHIFT=22)

        return src[:n].contiguous()
