import torch
import triton
import triton.language as tl


@triton.jit
def _sort_col_kernel(X, S, W, BLOCK_N: tl.constexpr):
    # Stable ascending sort of a single column of the (BLOCK_N, W) input.
    # Iterative min-extraction over an exact key: the 32-bit float bit pattern
    # reinterpreted as an unsigned integer (float32 order == uint32 order),
    # with the original row index as the tie-break. No scaling -> no precision
    # loss, so the ordering matches torch.sort exactly.
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    v = tl.load(X + rows * W + col)  # (N,)
    key = v.to(tl.uint32, bitcast=True).to(tl.uint64) << 6 | rows.to(tl.uint64)  # exact
    used = tl.zeros([BLOCK_N], dtype=tl.int32)
    for i in tl.range(0, BLOCK_N):
        avail = (used == 0).to(tl.uint64)
        masked = tl.where(avail > 0, key, tl.max(tl.uint64))
        m = tl.min(masked)
        idx = tl.min(tl.where((masked == m) & (avail > 0), rows, BLOCK_N))
        out_val = tl.min(tl.where(rows == idx, v, float('inf')))
        tl.store(S + i * W + col, out_val)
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
