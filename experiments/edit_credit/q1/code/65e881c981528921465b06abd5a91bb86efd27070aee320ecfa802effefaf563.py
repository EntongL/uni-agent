import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_dim1(X, Y, B, W, M, BLOCK_SIZE: tl.constexpr):
    # Softmax over the middle (dim=1) axis of a contiguous [B, M, W] tensor,
    # then exp. One program per (b, w) column, looping over M in tiles so the
    # reduction length need not fit a single block.
    b = tl.program_id(0)
    w = tl.program_id(1)
    base = X + b * (M * W) + w

    # First pass: running max over M.
    m_run = tl.full((), float("-inf"), tl.float32)
    for i in range(0, M, BLOCK_SIZE):
        idx = i + tl.arange(0, BLOCK_SIZE)
        mask = idx < M
        x = tl.load(base + idx * W, mask=mask, other=float("-inf"))
        m_run = tl.maximum(m_run, tl.max(x, 0))

    # Second pass: sum of exp(x - max) over M.
    s_run = tl.zeros((), tl.float32)
    for i in range(0, M, BLOCK_SIZE):
        idx = i + tl.arange(0, BLOCK_SIZE)
        mask = idx < M
        x = tl.load(base + idx * W, mask=mask, other=float("-inf"))
        s_run += tl.sum(tl.exp(x - m_run), 0)

    # Write: exp(softmax) for each element.
    for i in range(0, M, BLOCK_SIZE):
        idx = i + tl.arange(0, BLOCK_SIZE)
        mask = idx < M
        x = tl.load(base + idx * W, mask=mask, other=float("-inf"))
        sm = tl.exp(x - m_run) / s_run
        y = tl.exp(sm)
        tl.store(Y + b * (M * W) + idx * W + w, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, M, W = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(M)
        grid = (B, W)
        _softmax_exp_dim1[grid](x, y, B, W, M, BLOCK_SIZE=BLOCK_SIZE)
        return y
