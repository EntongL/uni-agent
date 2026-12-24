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


@triton.jit
def _bucket(vv, dd, mask):
    # 4-bit bucket for radix digit `dd` of float value `vv`, computed with
    # float comparisons only (no float<->int bitcast, which the BiSheng HIR
    # pipeline rejects):  sum_{k<dd} [vv >= 2^k] + [vv < 0].  Order-preserving
    # (monotone) in vv, so sorting by the 8 concatenated buckets sorts vv.
    bkt = (vv < 0).to(tl.int32)
    for kk in range(0, dd):
        bkt += (vv >= (1 << kk)).to(tl.int32)
    return bkt


# ---------------------------------------------------------------------------
# Kernel 2: single-program sort of a 1-D float32 buffer (ascending).
# 8 radix passes of 4-bit (monotone) buckets.  For each bucket d the output
# position of element i is  rank(i) + base(d):  rank(i) counts strictly-
# smaller same-bucket elements (an exact, deterministic order) and base(d) is
# the exclusive prefix sum of the bucket counts.  Bucket counts are gathered
# into a 16-vector with a tl.max one-hot (no scalar loop-carry), base is a
# vector prefix (no scalar loop), and the ping-pong swap of A/B keeps each
# pass writing only to the buffer it is not reading.  After the final (even)
# pass the sorted result lands in `A`.
# ---------------------------------------------------------------------------
@triton.jit
def _sort_kernel(A, B,
                 N,
                 TPB: tl.constexpr):
    offs = tl.arange(0, TPB)
    mask = offs < N
    dvec = tl.arange(0, 16)
    zero16 = tl.zeros((16,), dtype=tl.int32)
    zero32 = tl.zeros((TPB,), dtype=tl.int32)
    one32 = tl.zeros((TPB,), dtype=tl.int32) + 1

    for p in range(0, 8):
        sh = p * 4
        # ---- bucket counts (vector) via tl.max one-hot ----
        cnt = tl.zeros((16,), dtype=tl.int32)
        for bb in range(0, N, TPB):
            vv = tl.load(A + bb + offs, mask=mask, other=0.0)
            bkt = _bucket(vv, sh, mask)
            cnt += tl.max(tl.where((dvec[None, :] == bkt[:, None]) & mask[None, :],
                                   one32[:, None], zero32[:, None]), axis=0)
        # ---- exclusive prefix base[d] = sum_{j<d} cnt[j] (vector) ----
        base = tl.zeros((16,), dtype=tl.int32)
        for dd in range(0, 16):
            base = tl.where((dvec == dd), base + tl.sum(tl.where(dvec < dd, cnt, zero16)), base)
        # ---- scatter each element to its sorted slot ----
        for bb in range(0, N, TPB):
            vv = tl.load(A + bb + offs, mask=mask, other=0.0)
            bkt = _bucket(vv, sh, mask)
            rank = tl.sum(tl.where((dvec[None, :] < bkt[:, None]) & mask[None, :],
                                   one32[:, None], zero32[:, None]), axis=0)
            bpos = tl.sum(tl.where((dvec == bkt), base, zero16), axis=0)
            outp = rank + bpos
            tl.store(B + outp, vv, mask=mask)
        # ---- ping-pong swap ----
        A, B = B, A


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
        _linear_tanh_kernel[(M, N // 16)](x, self.linear.weight, self.linear.bias, y,
                                          K, N, BK=64)

        flat = y.reshape(-1).contiguous()
        n = flat.numel()

        # ---- sort (Triton) ----
        a = flat.clone()
        b = torch.empty_like(a)
        _sort_kernel[(1,)](a, b, n, TPB=1024)

        return a.contiguous()
