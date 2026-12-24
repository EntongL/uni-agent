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
# Parallel radix sort (counting sort) of a flat fp32 array, producing
# ascending order in Y.  Stable per-pass => overall ascending by value.
#   Y  : [N] fp32 values
#   SRC: [N] int32 source indices (0..N-1), permuted across passes
#   DST: [N] int32 destination indices
#   C  : [256] int32 per-bucket counts (reset by caller each pass)
#   OFF: [256] int32 exclusive prefix (start offset of each bucket)
#   W  : [P] int32 running write cursor per program (reset by caller each pass)
#   P  : number of programs, T : tile size (both constexpr)
# ===========================================================================
@triton.jit
def _radix_sort_kernel(Y, SRC, DST, C, OFF, W,
                       N, shift, P: tl.constexpr, T: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.arange(0, T)

    # ---- count pass (accumulate global bucket counts) ----
    for b in range(0, N, P * T):
        idx = b + pid * T + t
        m = idx < N
        x = tl.load(Y + idx, mask=m, other=0.0)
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

    # ---- scatter pass (stable, using running cursor) ----
    for b in range(0, N, P * T):
        idx = b + pid * T + t
        m = idx < N
        src = tl.load(SRC + idx, mask=m, other=0)
        x = tl.load(Y + src, mask=m, other=0.0)
        u = x.to(tl.uint32, bitcast=True)
        bkt = (u >> shift).to(tl.int32) & 0xFF
        off = tl.load(OFF + bkt, mask=m, other=0)
        base = off + W[pid]
        pos = base + tl.arange(0, T)
        tl.store(DST + pos, src, mask=m)
        wnew = W[pid] + tl.sum(tl.where(m, 1, 0), axis=0)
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

        # ---- radix sort the flattened values, in place into y ----
        total = M * N
        T = 128
        Tc = triton.next_power_of_2(T)
        P = (total + Tc - 1) // Tc
        P = min(P, 64)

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
            _radix_sort_kernel[(P,)](key, src, dst, C, OFF, Wcur,
                                     total, s, P=P, T=Tc)
            src, dst = dst, src

        # after 4 passes, 'src' holds the final permutation
        flat = y.reshape(-1)
        return flat[src]
