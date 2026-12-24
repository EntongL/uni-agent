import torch
import triton
import triton.language as tl


@triton.jit
def _sort_col_kernel(X, S, W, BLOCK_N: tl.constexpr, CHUNK: tl.constexpr):
    # Stable-sort the columns of the (BLOCK_N, W) input ascending.
    # Each program handles CHUNK columns.
    # rank[i] = #{j: v[j]<v[i]} + #{j: v[j]==v[i] and j<i}
    pid = tl.program_id(0)
    base = pid * CHUNK
    cols = base + tl.arange(0, CHUNK)
    col_mask = cols < W
    rows = tl.arange(0, BLOCK_N)
    v = tl.load(X + rows[:, None] * W + cols[None, :], mask=col_mask[None, :], other=0.0)  # (N, CHUNK)
    vi = v[:, None, :]
    vj = v[None, :, :]
    ri = rows[:, None, None]
    rj = rows[None, :, None]
    less = (vj < vi)
    eq_before = (vj == vi) & (rj < ri)
    rank = tl.sum(less.to(tl.int32), axis=1) + tl.sum(eq_before.to(tl.int32), axis=1)  # (N, CHUNK)
    rank3 = tl.reshape(rank, [BLOCK_N, 1, CHUNK])
    tl.store(S + rank3 * W + cols[None, :], v, mask=col_mask[None, :])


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
        CHUNK = 8
        _sort_col_kernel[((W + CHUNK - 1) // CHUNK,)](x, s, W, BLOCK_N=N, CHUNK=CHUNK)
        BLOCK_W = 32
        _repeat_copy_kernel[((W + BLOCK_W - 1) // BLOCK_W,)](s, out, W, R, BLOCK_W=BLOCK_W)
        return out
