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
# Kernel 2: single-program radix sort of a 1-D float32 buffer (ascending).
# 32-bit keys, 8 passes of 4 bits.  For each digit d the output position of
# element i is  rank(i) + base(d)  where rank(i) counts strictly-smaller
# same-digit elements (an exact, deterministic order) and base(d) is the
# exclusive prefix sum of the digit counts.  Digit counts and base(d) are
# scalar sums / a scalar prefix loop; the ping-pong swap of A/B keeps each
# pass writing only to the buffer it is not reading.  After the final (even)
# pass the sorted result lands in `A`.
# ---------------------------------------------------------------------------
@triton.jit
def _radix_sort_kernel(A, B,
                       N,
                       TPB: tl.constexpr):
    offs = tl.arange(0, TPB)
    mask = offs < N
    zero32 = tl.zeros((TPB,), dtype=tl.int32)
    one32 = tl.zeros((TPB,), dtype=tl.int32) + 1

    for p in range(0, 8):
        sh = p * 4
        # ---- exclusive prefix base[d] = sum_{j<d} cnt[j] (scalar loop) ----
        run = 0
        for dd in range(0, 16):
            c = 0
            for bb in range(0, N, TPB):
                vv = tl.load(A + bb + offs, mask=mask, other=0.0)
                d = ((vv.to(tl.uint32) >> sh) & 15).to(tl.int32)
                c += tl.sum(tl.where((d == dd) & mask, one32, zero32))
            # base[dd] = run (sum of counts of digits < dd); then advance
            base = run
            run += c
            # ---- scatter elements of digit dd to their sorted slots ----
            for bb in range(0, N, TPB):
                vv = tl.load(A + bb + offs, mask=mask, other=0.0)
                d = ((vv.to(tl.uint32) >> sh) & 15).to(tl.int32)
                rank = tl.sum(tl.where((d < dd) & mask, one32, zero32))
                outp = tl.where(d == dd, rank + base, 0)
                tl.store(B + outp, vv, mask=(d == dd) & mask)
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

        # ---- radix sort (Triton) ----
        a = flat.clone()
        b = torch.empty_like(a)
        _radix_sort_kernel[(1,)](a, b, n, TPB=1024)

        return a.contiguous()
