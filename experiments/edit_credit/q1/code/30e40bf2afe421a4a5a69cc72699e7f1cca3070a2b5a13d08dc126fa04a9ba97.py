import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_matmul_kernel(X, Out,
                        B, C, H, W,
                        BW: tl.constexpr, HW: tl.constexpr,
                        BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr,
                        BLOCK_K: tl.constexpr, BLOCK_J: tl.constexpr,
                        HW_BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_k = tl.program_id(2)

    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    ks_ok = ks < C
    bmask = (pid_b < B) & ks_ok

    x_base = X + pid_b * C * HW
    out_base = Out + (pid_b * C + pid_c) * C

    # ---- Phase 1: adaptive average pool each channel k (mean over H*W) ----
    # accumulate sum[k, hw] over hw, then mean = sum / HW
    s0 = tl.zeros((BLOCK_K, HW_BLOCK), dtype=tl.float32)
    s1 = tl.zeros((BLOCK_K, HW_BLOCK), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_K, HW_BLOCK), dtype=tl.float32)
    s3 = tl.zeros((BLOCK_K, HW_BLOCK), dtype=tl.float32)
    s4 = tl.zeros((BLOCK_K, HW_BLOCK), dtype=tl.float32)
    s5 = tl.zeros((BLOCK_K, HW_BLOCK), dtype=tl.float32)
    s6 = tl.zeros((BLOCK_K, HW_BLOCK), dtype=tl.float32)
    s7 = tl.zeros((BLOCK_K, HW_BLOCK), dtype=tl.float32)
    for h in range(0, H):
        base = x_base + h * W
        r0 = tl.load(base + ks[:, None] * HW + tl.arange(0, HW_BLOCK)[None, :],
                     mask=bmask[:, None], other=0.0)
        r1 = tl.load(base + ks[:, None] * HW + (W + tl.arange(0, HW_BLOCK))[None, :],
                     mask=bmask[:, None], other=0.0)
        r2 = tl.load(base + ks[:, None] * HW + (2 * W + tl.arange(0, HW_BLOCK))[None, :],
                     mask=bmask[:, None], other=0.0)
        r3 = tl.load(base + ks[:, None] * HW + (3 * W + tl.arange(0, HW_BLOCK))[None, :],
                     mask=bmask[:, None], other=0.0)
        r4 = tl.load(base + ks[:, None] * HW + (4 * W + tl.arange(0, HW_BLOCK))[None, :],
                     mask=bmask[:, None], other=0.0)
        r5 = tl.load(base + ks[:, None] * HW + (5 * W + tl.arange(0, HW_BLOCK))[None, :],
                     mask=bmask[:, None], other=0.0)
        r6 = tl.load(base + ks[:, None] * HW + (6 * W + tl.arange(0, HW_BLOCK))[None, :],
                     mask=bmask[:, None], other=0.0)
        r7 = tl.load(base + ks[:, None] * HW + (7 * W + tl.arange(0, HW_BLOCK))[None, :],
                     mask=bmask[:, None], other=0.0)
        s0 += r0
        s1 += r1
        s2 += r2
        s3 += r3
        s4 += r4
        s5 += r5
        s6 += r6
        s7 += r7
    S = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7          # [K, HW]
    P = tl.sum(S, 1) / HW                               # [K] pooled value per channel

    # ---- Phase 2: out[b,c,k] = sum_j P[b,c,j] * P[b,j,k]  (j in [0,C)) ----
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for jb in range(0, C, BLOCK_J):
        js = jb + tl.arange(0, BLOCK_J)
        jmask = js < C
        pj = tl.load(x_base + js * HW, mask=jmask, other=0.0)          # [J]
        pj = tl.sum(pj, 0) / HW
        acc += tl.sum(pj[:, None] * P[None, :], 0)

    tl.store(out_base + ks, acc, mask=bmask)


def _pool_matmul(x):
    B, C, H, W = x.shape
    x32 = x.contiguous().to(torch.float32)
    out = torch.empty((B, C, 1, C), device=x.device, dtype=torch.float32)

    HW = H * W
    HW_BLOCK = max(triton.next_power_of_2(W), 8)
    BLOCK_K = 64
    BLOCK_J = 64
    grid = (triton.cdiv(B, 1), triton.cdiv(C, 1), triton.cdiv(C, BLOCK_K))
    _pool_matmul_kernel[grid](x32, out, B, C, H, W,
                              BW=triton.next_power_of_2(B), HW=HW,
                              BLOCK_B=1, BLOCK_C=1,
                              BLOCK_K=BLOCK_K, BLOCK_J=BLOCK_J,
                              HW_BLOCK=HW_BLOCK)
    return out.view(B, C, 1, C)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        B, C, H, W = x.shape
        if self.output_size is None or (self.output_size[0] == 1 and self.output_size[1] == 1):
            return _pool_matmul(x)
        # Fallback for any non-(1,1) adaptive pool target (reference uses (1,1)).
        xp = torch.nn.functional.adaptive_avg_pool2d(x, self.output_size)
        return torch.matmul(xp, xp)
