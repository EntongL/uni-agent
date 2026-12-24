import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (dim == last dim, 2-D input):
#   sorted, _ = torch.sort(x, dim)
#   min_val   = torch.amin(sorted, dim)          # == x.min(dim)
#   return torch.minimum(x, min_val.unsqueeze(dim).expand_as(x))
#
# min_val is the minimum of each line along `dim`; every element of a line is
# >= that line's minimum, so torch.minimum(x, min_val) == min_val everywhere.
# The result therefore equals the per-line minimum, broadcast back to x's shape
# and dtype.  We compute the per-line reduction in Triton, then expand it back
# to the full (M, R) output tile and store it.
# ---------------------------------------------------------------------------


@triton.jit
def _amin_expand_kernel(Xp, Outp, M, R, BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_R)

    mask_m = rm < M
    # load a (BLOCK_M, BLOCK_R) tile of x (rows = lines, cols = reduction dim)
    offs = rm[:, None] * R + rn[None, :]
    mask = mask_m[:, None]
    x = tl.load(Xp + offs, mask=mask, other=float('inf'))

    # reduce over the reduction dim -> per-line minimum (shape BLOCK_M)
    amin = tl.min(x, axis=1)

    # expand back to (BLOCK_M, BLOCK_R) and store
    tl.store(Outp + offs, amin[:, None] + rn[None, :] * 0.0, mask=mask)


def _launch(x, dim, out, BLOCK_R):
    M = x.shape[0]
    R = x.shape[1]
    BLOCK_M = 8
    grid = (triton.cdiv(M, BLOCK_M),)
    _amin_expand_kernel[grid](x, out, M, R, BLOCK_M=BLOCK_M, BLOCK_R=BLOCK_R)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # handle arbitrary reduction dim by moving it to the last axis
        x2 = x.movedim(self.dim, -1)
        # contiguous view for a clean (M, R) 2-D layout
        x2 = x2.contiguous()
        M = x2.shape[0]
        R = x2.shape[1]
        out2 = torch.empty_like(x2)
        BLOCK_R = triton.next_power_of_2(max(R, 1))
        _launch(x2, self.dim, out2, BLOCK_R)
        # move the reduced axis back to its original position
        return out2.movedim(-1, self.dim)
