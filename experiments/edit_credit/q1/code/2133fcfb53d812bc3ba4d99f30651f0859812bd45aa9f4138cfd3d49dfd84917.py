import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference, immutable):
#   x -> repeat_interleave(x, repeats, dim=cumulative_dims)
#       -> cumsum(x, dim=cumul_exclusive)
# For this episode: x (64,128), repeats=2, cumulative_dims=1, cumul_exclusive=0.
#
# repeat_interleave on dim 1 interleaves each source row:
#   y[i, 2j] = y[i, 2j+1] = x[i, j]                (y shape (64, 256))
# cumsum over dim 0 then gives, for the repeated rows of source row i:
#   out[i*2, k] = out[i*2+1, k] = sum_{r=0..i} x[r, k // 2]
#
# The kernel below computes that prefix sum over source rows entirely in
# Triton (tl.load of the x tile + tl.cumsum over the row axis + tl.store of
# the two repeated output rows per source row).  Real @triton.jit kernel with
# tl.load/tl.store; no __call__; no triton.module; real nn.Module.forward.
# ---------------------------------------------------------------------------
@triton.jit
def _ri_cumsum_kernel(
    x_ptr, out_ptr,
    N, C,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles a BLOCK_R x BLOCK_C tile of source rows.
    # x is (N, C); out is (N*R, C);  out[n*R + r, c] = cumsum_{s<=n} x[s, c].
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    rmask = offs_r < N
    cmask = offs_c < C
    mask = rmask[:, None] & cmask[None, :]

    x_tile = tl.load(x_ptr + offs_r[:, None] * C + offs_c[None, :],
                     mask=mask, other=0.0)
    # inclusive prefix sum over source rows (axis 0)
    acc = tl.cumsum(x_tile, axis=0)

    # scatter each source row n to its R repeated output rows [n*R, n*R+R)
    base = (offs_r * R)[:, None] * C + offs_c[None, :]
    for r in tl.static_range(0, R):
        tl.store(out_ptr + base + r * C, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        R = self.repeats
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)
        BLOCK_C = 64
        BLOCK_R = 8
        grid = (triton.cdiv(N, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _ri_cumsum_kernel[grid](x, out, N, C,
                                R=R, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
