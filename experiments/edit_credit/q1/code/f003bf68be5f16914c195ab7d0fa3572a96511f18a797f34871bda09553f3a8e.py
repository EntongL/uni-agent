import torch
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_hardtanh_logsumexp_kernel(
    X_ptr,
    OUT_ptr,
    M,  # number of rows
    N,  # number of cols (dim=1)
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X_ptr + row * N

    # Load the entire row in blocks
    m_val = tl.full((BLOCK_N,), float('-inf'), dtype=tl.float32)
    sum_exp = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask)

        # hardsigmoid: relu6(x + 3) / 6
        hs = tl.maximum(tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0), 0.0) / 6.0

        # hardtanh: clamp to [1, 6]
        ht = tl.maximum(tl.minimum(hs, 6.0), 1.0)

        # For logsumexp: track max and sum of exp
        m_new = tl.maximum(m_val, ht)
        # rescale previous sum_exp
        sum_exp = sum_exp * tl.exp(m_val - m_new) + tl.exp(ht - m_new)
        m_val = m_new

    # logsumexp = m + log(sum_exp)
    # sum_exp is a vector of BLOCK_N elements, but we need scalar
    # Actually, we need to reduce properly. Let me redo this.
    # The issue: m_val and sum_exp are vectors here. We need scalar reductions.
    # Let me use a different approach: compute max first, then sum exp(x - max)


@triton.jit
def _logsumexp_kernel(
    X_ptr,
    OUT_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X_ptr + row * N

    # Two-pass: first find max, then compute sum exp(x - max)
    m_val = float('-inf')
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=float('-inf'))

        # hardsigmoid: relu6(x + 3) / 6
        hs = tl.maximum(tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0), 0.0) / 6.0
        # hardtanh: clamp to [1, 6]
        ht = tl.maximum(tl.minimum(hs, 6.0), 1.0)

        tile_max = tl.max(ht, axis=0)
        m_val = tl.maximum(m_val, tile_max)

    # Second pass: sum exp(ht - m_val)
    sum_exp = 0.0
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=float('-inf'))

        hs = tl.maximum(tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0), 0.0) / 6.0
        ht = tl.maximum(tl.minimum(hs, 6.0), 1.0)

        e = tl.exp(ht - m_val)
        e = tl.where(mask, e, 0.0)
        sum_exp += tl.sum(e, axis=0)

    result = m_val + tl.log(sum_exp)
    tl.store(OUT_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _logsumexp_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
