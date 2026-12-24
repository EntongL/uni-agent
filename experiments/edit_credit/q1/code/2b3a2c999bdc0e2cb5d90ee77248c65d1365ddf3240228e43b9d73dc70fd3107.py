import torch
import triton
import triton.language as tl


@triton.jit
def _sort_col_kernel(X, S, W, BLOCK_N: tl.constexpr):
    # Stable-sort a single column of the (BLOCK_N, W) input ascending.
    # Iterative min-extraction: at step i, pick the smallest value among the
    # not-yet-used elements (ties broken by original row index), write it to
    # output row i. O(N^2) scalar ops, no N x N tensor.
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    v = tl.load(X + rows * W + col)  # (BLOCK_N,)
    used = tl.zeros([BLOCK_N], dtype=tl.int32)
    for i in tl.range(0, BLOCK_N):
        avail = (used == 0).to(tl.int32)
        # mask unavailable (already-used) slots with +inf so they never win
        masked = tl.where(avail > 0, v, float('inf'))
        # among ties on value, the smaller row index wins (stable)
        key = masked * 100000.0 + rows.to(tl.float32)
        m = tl.min(key)
        idx = tl.min(tl.where((key == m) & (avail > 0), rows, BLOCK_N))
        tl.store(S + i * W + col, tl.min(tl.where(rows == idx, v, float('inf'))))
        used = tl.where(rows == idx, 1, used)


@triton.jit
def _repeat_copy_kernel(S, OUT, W, R, BLOCK_W: tl.constexpr):
    # out[i*R + k, c] = S[i, c] for k in [0, R).
    pid = tl.program_id(0)
    c = pid * BLOCK_W + tl.arange(0, BLOCK_W)
    cmask = c < W
    for i in tl.range(0, 1024):
        row = tl.load(S + i * W + c, mask=cmask, other=0.0)
        for k in tl.range(0, R):
            tl.store(OUT + (i * R + k) * W + c, row, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        R = self.repeat_interleave_dimensions
        s = torch.empty((N, W), dtype=x.dtype, device=x.device)
        out = torch.empty((N * R, W), dtype=x.dtype, device=x.device)
        _sort_col_kernel[(W,)](x, s, W, BLOCK_N=N)
        BLOCK_W = 32
        _repeat_copy_kernel[((W + BLOCK_W - 1) // BLOCK_W,)](s, out, W, R, BLOCK_W=BLOCK_W)
        return out
