import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diff_prod_kernel(x1_ptr, x2_ptr, out_ptr, M, N, BLOCK_HALF: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_HALF)

    # First half [0, BLOCK_HALF)
    mask1 = offs < N
    x1a = tl.load(x1_ptr + row * N + offs, mask=mask1, other=0.0)
    x2a = tl.load(x2_ptr + row * N + offs, mask=mask1, other=0.0)
    da = x1a - x2a
    neg_a = tl.where(mask1, -da, 0.0)
    m_a = tl.max(neg_a, axis=0)
    logsum_a = m_a + tl.log(tl.sum(tl.exp(m_a - neg_a), axis=0))
    cnt_a = tl.sum(tl.where(mask1 & (da < 0), 1, 0), axis=0)
    sign_a = tl.where((cnt_a % 2) == 0, 1.0, -1.0)
    prod_a = sign_a * tl.exp(logsum_a)

    # Second half [BLOCK_HALF, 2*BLOCK_HALF)
    mask2 = offs < (N - BLOCK_HALF)
    x1b = tl.load(x1_ptr + row * N + BLOCK_HALF + offs, mask=mask2, other=0.0)
    x2b = tl.load(x2_ptr + row * N + BLOCK_HALF + offs, mask=mask2, other=0.0)
    db = x1b - x2b
    neg_b = tl.where(mask2, -db, 0.0)
    m_b = tl.max(neg_b, axis=0)
    logsum_b = m_b + tl.log(tl.sum(tl.exp(m_b - neg_b), axis=0))
    cnt_b = tl.sum(tl.where(mask2 & (db < 0), 1, 0), axis=0)
    sign_b = tl.where((cnt_b % 2) == 0, 1.0, -1.0)
    prod_b = sign_b * tl.exp(logsum_b)

    tl.store(out_ptr + row, prod_a * prod_b)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_HALF = triton.next_power_of_2(N) // 2
        _diff_prod_kernel[(M,)](x1, x2, out, M, N, BLOCK_HALF=BLOCK_HALF)
        return out
