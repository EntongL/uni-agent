import torch
import torch.nn as nn
import triton
import triton.language as tl


# ===========================================================================
# Fused Linear (y = x @ W^T + b) followed by tanh.
#   x : [M, K]  (M=batch, K=in_features)
#   W : [N, K]  (N=out_features)
#   b : [N]
#   out : [M, N]
# ===========================================================================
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


# ===========================================================================
# One radix-sort (counting-sort) pass.  Stable, ascending by bucket.
#   Y  : [N] fp32 values (read via SRC permutation)
#   SRC: [N] int32 source indices
#   DST: [N] int32 destination indices (written)
#   C  : [256] int32 per-bucket counts (zeroed by caller)
#   OFF: [256] int32 exclusive prefix
#   W  : [P] int32 running write cursor (zeroed by caller)
#   N  : total (constexpr), shift : bit shift (constexpr)
#   P  : programs, T : tile size, NT : N // T  (all constexpr)
# ===========================================================================
@triton.jit
def _radix_pass(Y, SRC, DST, C, OFF, W,
                N: tl.constexpr, shift: tl.constexpr,
                P: tl.constexpr, T: tl.constexpr, NT: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.arange(0, T)

    # ---- count pass (statically unrolled) ----
    for j in tl.static_range(NT):
        idx = pid * T + j * P * T + t
        x = tl.load(Y + idx)
        u = x.to(tl.uint32, bitcast=True)
        bkt = (u >> shift).to(tl.int32) & 0xFF
        for k in tl.static_range(256):
            c = tl.sum(tl.where(bkt == k, 1, 0), axis=0)
            if c != 0:
                tl.atomic_add(C + k, c)

    # ---- prefix / exclusive-offset pass (single program) ----
    if pid == 0:
        rk = tl.arange(0, 256)
        cc = tl.load(C + rk)
        excl = tl.cumsum(cc, axis=0) - cc
        tl.store(OFF + rk, excl)

    # ---- scatter pass (stable, statically unrolled) ----
    for j in tl.static_range(NT):
        idx = pid * T + j * P * T + t
        src = tl.load(SRC + idx)
        x = tl.load(Y + src)
        u = x.to(tl.uint32, bitcast=True)
        bkt = (u >> shift).to(tl.int32) & 0xFF
        off = tl.load(OFF + bkt)
        base = off + W[pid]
        pos = base + t
        tl.store(DST + pos, src)
        wnew = W[pid] + T
        tl.store(W + pid, wnew)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        Wm = self.linear.weight          # [N, K]
        b = self.linear.bias             # [N]

        x2d = x.contiguous()
        Wc = Wm.contiguous()
        bc = b.contiguous()

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(32, triton.next_power_of_2(M))
        BN = min(32, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x2d, Wc, bc, y, M, N, K, BM=BM, BN=BN, BK=BK)

        # ---- radix sort the flattened values, producing a permutation ----
        total = M * N
        T = 64
        P = total // T                    # exact (16384 / 64 = 256)
        NT = max(1, total // (P * T))     # 1

        device = x.device
        C = torch.empty(256, device=device, dtype=torch.int32)
        OFF = torch.empty(256, device=device, dtype=torch.int32)
        Wcur = torch.empty(P, device=device, dtype=torch.int32)
        src = torch.arange(total, device=device, dtype=torch.int32)
        dst = torch.empty(total, device=device, dtype=torch.int32)

        # unsigned-ordered key: flip sign bit so ascending uint == ascending float
        for s in range(0, 32, 8):
            key = y.view(torch.int32) ^ 0x80000000
            C.fill_(0)
            Wcur.fill_(0)
            _radix_pass[(P,)](key, src, dst, C, OFF, Wcur,
                              total, s, P=P, T=T, NT=NT)
            src, dst = dst, src

        # after 4 passes, 'src' holds the final ascending permutation
        flat = y.reshape(-1)
        return flat[src]
