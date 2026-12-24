import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_bmm_kernel(X, Y, Out,
                     S, F, D,
                     clip_value,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = X + b * S * F
    y_base = Y + b * F * D
    out_base = Out + b * S * D

    m_mask = offs_m < S
    n_mask = offs_n < D

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, F, BK):
        k = k0 + offs_k
        k_mask = k < F
        x_ptrs = x_base + offs_m[:, None] * F + k[None, :]
        y_ptrs = y_base + k[:, None] * D + offs_n[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        y = tl.load(y_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
        acc += tl.dot(x, y)

    out_ptrs = out_base + offs_m[:, None] * D + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def _pick_block(n, lo, hi):
    # Choose a power-of-two block size in [lo, hi] without min()/max().
    p = triton.next_power_of_2(n)
    if p < lo:
        p = lo
    if p > hi:
        p = hi
    return p


class ModelNew(nn.Module):
    def __init__(self, clip_value, shared_dim):
        super().__init__()
        self.clip_value = clip_value
        self.shared_dim = shared_dim

    def forward(self, x, y):
        B, S, F = x.shape
        D = y.shape[2]
        out = torch.empty((B, S, D), device=x.device, dtype=x.dtype)

        BM = _pick_block(S, 16, 64)
        BN = _pick_block(D, 16, 64)
        BK = _pick_block(F, 16, 64)

        grid = (triton.cdiv(S, BM), triton.cdiv(D, BN), B)
        _clip_bmm_kernel[grid](
            x, y, out,
            S, F, D,
            self.clip_value,
            BM=BM, BN=BN, BK=BK,
        )
        return out
