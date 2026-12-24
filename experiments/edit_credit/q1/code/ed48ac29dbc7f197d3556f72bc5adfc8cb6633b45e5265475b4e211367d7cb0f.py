import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(X, OUT, W, R, BLOCK_N: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles BLOCK_W columns of the (BLOCK_N, W) input.
    # For each column: stable-sort the BLOCK_N values ascending, then write
    # each sorted value into R consecutive rows of OUT (repeat_interleave dim=0).
    pid = tl.program_id(0)
    cols = pid * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < W

    rows = tl.arange(0, BLOCK_N)
    vals = tl.load(X + rows[:, None] * W + cols[None, :],
                   mask=col_mask[None, :], other=0.0)  # (BLOCK_N, BLOCK_W)

    # Stable rank of each element within its column.
    # rank[i] = #{j: vals[j] < vals[i]} + #{j: vals[j] == vals[i] and j < i}
    vi = vals[:, None, :]      # (BLOCK_N, 1, BLOCK_W)
    vj = vals[None, :, :]      # (1, BLOCK_N, BLOCK_W)
    ri = rows[:, None, None]   # (BLOCK_N, 1, 1)
    rj = rows[None, :, None]   # (1, BLOCK_N, 1)
    less = (vj < vi)                                    # (BLOCK_N, BLOCK_N, BLOCK_W)
    equal_before = (vj == vi) & (rj < ri)               # (BLOCK_N, BLOCK_N, BLOCK_W)
    rank = tl.sum(less.to(tl.int32), axis=1) + tl.sum(equal_before.to(tl.int32), axis=1)  # (BLOCK_N, BLOCK_W)

    # OUT row for sorted element i, repeat k is i*R + k.
    for k in tl.range(0, R):
        out_rows = rank * R + k  # (BLOCK_N, BLOCK_W)
        mask = col_mask[None, :]
        tl.store(OUT + out_rows * W + cols[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, W), dtype=x.dtype, device=x.device)
        BLOCK_N = N
        BLOCK_W = 32
        grid = ((W + BLOCK_W - 1) // BLOCK_W,)
        _sort_repeat_kernel[grid](x, out, W, R, BLOCK_N=BLOCK_N, BLOCK_W=BLOCK_W)
        return out
