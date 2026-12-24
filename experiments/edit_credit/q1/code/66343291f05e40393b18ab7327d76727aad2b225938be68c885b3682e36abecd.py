import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused SiLU -> clip -> Linear GEMM
#
#   act[i, k] = clip( x[i, k] * sigmoid(x[i, k]), clip_min, clip_max )
#   out[i, j] = sum_k act[i, k] * W[j, k] + b[j]
#
# A : x  (M=batch, K=input_features)           row-major
# W : weight (N=output_features, K=input_feat) row-major [PyTorch Linear layout]
# b : bias   (N=output_features)
# out: (M, N) row-major
#
# The SiLU+clip elementwise op is fused into the load of the A operand inside
# the K-loop, so it stays register/scratch-side rather than a separate HBM
# tensor round-trip.
# ---------------------------------------------------------------------------


@triton.jit
def _silu_clip_gemm_kernel(
    x_ptr,          # *f32  (M, K)
    w_ptr,          # *f32  (N, K)
    b_ptr,          # *f32  (N,)
    out_ptr,        # *f32  (M, N)
    clip_min,
    clip_max,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    rm_mask = rm < M
    rn_mask = rn < N

    x_ptrs = x_ptr + (rm[:, None] * K + rk[None, :])
    w_ptrs = w_ptr + (rn[:, None] * K + rk[None, :])

    acc = tl.zeros((BM, BN), dtype=torch.float32)

    for _k in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            if EVEN_MN:
                xblk = tl.load(x_ptrs)
                wblk = tl.load(w_ptrs)
            else:
                xblk = tl.load(x_ptrs, mask=rm_mask[:, None], other=0.0)
                wblk = tl.load(w_ptrs, mask=rn_mask[:, None], other=0.0)
        else:
            rk_in = _k * BK + rk
            kc = rk_in[None, :] < K
            xblk = tl.load(x_ptrs, mask=((rm_mask[:, None] if not EVEN_MN else rk[:, None] >= 0) & kc), other=0.0)
            wblk = tl.load(w_ptrs, mask=((rn_mask[:, None] if not EVEN_MN else rk[:, None] >= 0) & kc), other=0.0)

        # fused SiLU + clip on the freshly loaded A tile
        act = xblk * tl.sigmoid(xblk)
        act = tl.maximum(act, clip_min)
        act = tl.minimum(act, clip_max)

        # out[i, j] += sum_k act[i, k] * W[j, k]
        acc = tl.dot(act, tl.trans(wblk), acc)

        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + rn, mask=(rn_mask if not EVEN_MN else None), other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    if EVEN_MN:
        tl.store(out_ptrs, acc)
    else:
        tl.store(out_ptrs, acc, mask=(rm_mask[:, None] & rn_mask[None, :]))


def _pw2(x):
    """smallest power of two >= x (assumes x >= 1)"""
    n = 1
    while n < x:
        n <<= 1
    return n


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.silu = nn.SiLU()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.linear = nn.Linear(input_features, output_features)

    def forward(self, x):
        xf = x.float()
        M, K = xf.shape
        N = self.linear.out_features

        W = self.linear.weight.detach()          # (N, K)
        b = self.linear.bias.detach()            # (N,)
        if not W.is_contiguous():
            W = W.contiguous()
        if not b.is_contiguous():
            b = b.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        # M / N tile dims: power of two in [16, 64], never exceeding the dim.
        # If dim < 16 we still need a >=16 tl.dot operand; mask covers it.
        def pick_tile(d):
            cap = _pw2(d) if d >= 16 else 16
            t = 64
            while t > d and t > 16:
                t >>= 1
            # ensure t <= cap when cap>=16, else keep min 16 (masked)
            if cap >= 16 and t > cap:
                t = cap
            if t < 16:
                t = 16
            return t

        BM = pick_tile(M)
        BN = pick_tile(N)

        # BK power-of-two in [16,32]; prefer a divisor of K for the fast EVEN path.
        if K >= 32 and K % 32 == 0:
            BK = 32
        elif K >= 16 and K % 16 == 0:
            BK = 16
        else:
            BK = 16
            if K < 16:
                BK = max(16, _pw2(max(1, K)))  # masked path pads K
        EVEN_K = (K % BK == 0) and (K >= BK)

        EVEN_MN = (M % BM == 0) and (N % BN == 0) and (M >= BM) and (N >= BN)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_clip_gemm_kernel[grid](
            xf, W, b, out,
            float(self.clip_min), float(self.clip_max),
            M, N, K,
            BM=BM, BN=BN, BK=BK, EVEN_K=EVEN_K, EVEN_MN=EVEN_MN,
        )

        if x.dtype != out.dtype:
            out = out.to(x.dtype)
        return out
