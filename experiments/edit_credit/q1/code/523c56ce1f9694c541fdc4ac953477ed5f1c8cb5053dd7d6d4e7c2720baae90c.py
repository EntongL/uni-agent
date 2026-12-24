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
# 32-bit keys, 8 passes of 4 bits.  Counting-sort + exclusive scan + scatter
# into an OUT buffer, with a ping-pong swap of in/out so no pass writes into
# the buffer it is still reading.  The final sorted result lands in `A`
# (the buffer whose role is "in" after the last pass).
# ---------------------------------------------------------------------------
@triton.jit
def _radix_sort_kernel(A, B, CNT,
                       N,
                       TPB: tl.constexpr):
    offs = tl.arange(0, TPB)
    mask = offs < N
    dvec = tl.arange(0, 16)

    # 8 radix passes over the 32-bit float32 key, 4 bits each.
    for p in range(0, 8):
        sh = p * 4
        # ---- counting-sort pass 1: count digits into CNT (zeroed) ----
        for dd in range(0, 16):
            tl.store(CNT + dd, 0)
        for bb in range(0, N, TPB):
            vv = tl.load(A + bb + offs, mask=mask, other=0.0)
            digit = ((vv.to(tl.uint32) >> sh) & 15).to(tl.int32)
            tl.atomic_add(CNT + digit, 1)
        # ---- exclusive scan over the 16 digit counts ----
        cs = tl.zeros((16,), dtype=tl.int32)
        for dd in range(0, 16):
            cs = tl.where((dvec == dd), cs + tl.load(CNT + dd), cs)
            tl.store(CNT + dd, cs)
        # ---- scatter into B using the cumulative offsets ----
        for bb in range(0, N, TPB):
            vv = tl.load(A + bb + offs, mask=mask, other=0.0)
            digit = ((vv.to(tl.uint32) >> sh) & 15).to(tl.int32)
            base = tl.load(CNT + digit)
            pos = tl.where(offs < N, bb + offs, 1 << 30)
            tl.atomic_min(CNT + digit, pos)
            tl.store(B + bb + offs, vv, mask=mask)
        # ---- swap roles so the next pass reads from B ----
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
        cnt = torch.empty(16, dtype=torch.int32, device=dev)
        _radix_sort_kernel[(1,)](a, b, cnt, n, TPB=1024)

        return a.contiguous()
