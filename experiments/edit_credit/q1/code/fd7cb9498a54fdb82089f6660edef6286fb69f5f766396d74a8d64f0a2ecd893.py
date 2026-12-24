import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused SiLU -> clip -> Linear GEMM  (candidate ModelNew for KernelGYM)
#
#   act[i, k] = clip( x[i, k] * sigmoid(x[i, k]), clip_min, clip_max )
#   out[i, j] = sum_k act[i, k] * W[j, k] + b[j]
#
# A : x    (M=batch, K=input_features)           row-major
# W : weight (N=output_features, K=input_feat)   row-major [PyTorch Linear]
# b : bias   (N=output_features)
# out: (M, N) row-major, computed in fp32 then cast to x.dtype
#
# SiLU+clip is fused into the A-operand load inside the K-loop (register-side),
# so no separate activation tensor is materialised in HBM.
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
    M_FULL: tl.constexpr,   # M is a multiple of BM  -> drop M mask
    N_FULL: tl.constexpr,   # N is a multiple of BN  -> drop N mask
    K_FULL: tl.constexpr,   # K is a multiple of BK  -> drop K mask
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk0 = tl.arange(0, BK)

    rm_b = rm < M
    rn_b = rn < N

    x_base = x_ptr + rm[:, None] * K + rk0[None, :]
    w_base = w_ptr + rn[:, None] * K + rk0[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for kk in range(0, (K + BK - 1) // BK):
        kc = (kk * BK + rk0) < K                  # (BK,) K-validity this iter

        # ---- A mask (BM, BK) ----
        if K_FULL:
            xa = (None if M_FULL else rm_b[:, None])
        else:
            kc2 = kc[None, :]
            xa = kc2 if M_FULL else (rm_b[:, None] & kc2)
        # ---- W mask (BN, BK) ----
        if K_FULL:
            wa = (None if N_FULL else rn_b[:, None])
        else:
            kc2 = kc[None, :]
            wa = kc2 if N_FULL else (rn_b[:, None] & kc2)

        xa_full = x_base + kk * BK
        wa_full = w_base + kk * BK
        xb = tl.load(xa_full) if xa is None else tl.load(xa_full, mask=xa, other=0.0)
        wb = tl.load(wa_full) if wa is None else tl.load(wa_full, mask=wa, other=0.0)

        act = xb * tl.sigmoid(xb)                 # fused SiLU
        act = tl.maximum(act, clip_min)           # clip low
        act = tl.minimum(act, clip_max)           # clip high

        acc = tl.dot(act, tl.trans(wb), acc)

    bias = tl.load(b_ptr + rn) if N_FULL else tl.load(b_ptr + rn, mask=rn_b, other=0.0)
    acc += bias[None, :]

    optr = out_ptr + rm[:, None] * N + rn[None, :]
    if M_FULL and N_FULL:
        tl.store(optr, acc)
    else:
        tl.store(optr, acc, mask=rm_b[:, None] & rn_b[None, :])


def _tile16_64(d):
    """tile edge in {16,32,64}: largest pow2 <= max(d,16), floored at 16."""
    hi = d if d >= 16 else 16
    t = 64
    while t > hi and t > 16:
        t >>= 1
    return t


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

        BM = _tile16_64(M)
        BN = _tile16_64(N)

        # BK in {16,32}; prefer a clean divisor of K for the unmasked K-loop.
        if K >= 32 and (K % 32) == 0:
            BK = 32
        elif (K % 16) == 0:
            BK = 16
        else:
            BK = 16

        M_FULL = (M % BM == 0)
        N_FULL = (N % BN == 0)
        K_FULL = (K % BK == 0)

        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _silu_clip_gemm_kernel[grid](
            xf, W, b, out,
            float(self.clip_min), float(self.clip_max),
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            M_FULL=M_FULL, N_FULL=N_FULL, K_FULL=K_FULL,
        )

        if x.dtype != out.dtype:
            out = out.to(x.dtype)
        return out
