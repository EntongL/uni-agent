import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.Model):
#   x_all = torch.all(x, dim=1, keepdim=True)     # reduced dim index 1
#   y     = nn.Identity(x_all)                    # identity
#   return y
#
# get_inputs gives x of shape (B, S, H, W) = (64, 1, 1024, 128), fp32.
# dim=1 has size S == 1, so keepdim keeps that axis at size 1 and the reduction
# over a single element is just  logical_nonzero(x[b,0,h,w]) == (x[b,0,h,w] != 0).
# Output is a bool tensor with the SAME shape/layout as x  -> purely elementwise.
#
# General safety: if S > 1 we still emit correct bools via a real reduction kernel
# (AND over dim=1) so the candidate is not hard-wired to one width.
# ---------------------------------------------------------------------------


@triton.jit
def _nz_contig_kernel(
    X,        # *src contiguous, any float/int dtype
    OUT,      # *out bool contiguous
    N,        # total element count (runtime int)
    BLOCK_SIZE: tl.constexpr,
):
    # Fixed elementwise nonzero->bool over a contiguous N-element buffer.
    # Program pid owns contiguous tile [pid*TILE, pid*TILE + TILE).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(X + offs, mask=mask)
    tl.store(OUT + offs, (xv != 0), mask=mask)


@triton.jit
def _and_over_dim1_kernel(
    X,        # *src shape (B, S, R) contiguous, R = H*W (or prod of trailing dims)
    OUT,      # *out bool shape (B, S, R) contiguous (keepdim: value replicated across S)
    B, S, R,  # runtime dims
    RPER: tl.constexpr,   # = R (used to build (h,w)->r only if needed; not needed)
    TILE_R: tl.constexpr,
):
    # One program per (b, r-tile). Reduce (logical AND) over the S slice of dim=1,
    # which lives at x[(b*S + s)*R + r] for s in [0,S). Store replicated to OUT[(b*S+s)*R+r].
    b = tl.program_id(0)
    rtile = tl.program_id(1)
    r = rtile * TILE_R + tl.arange(0, TILE_R)
    rmask = r < R

    # base for (b, s=0, r): (b*S)*R + r ; step between consecutive s is R.
    acc_valid = tl.full((TILE_R,), True, tl.int1)
    acc_any = tl.zeros((TILE_R,), tl.int1)   # OR of zeros -> detects a False
    for s in range(S):
        ptr = ((b * S + s) * R) + r
        xv = tl.load(X + ptr, mask=rmask, other=0)
        nz = (xv != 0)
        # all_true across s means no element was zero.
        acc_valid = acc_valid & nz
    # acc_valid[b,r] == AND over s of (x[b,s,r]!=0)
    out_row0 = (b * S) * R + r
    # replicate across the keepdim S axis (value identical for each kept index)
    for s in range(S):
        optr = ((b * S + s) * R) + r
        tl.store(OUT + optr, acc_valid, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)
        self._input_dim = int(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        nd = x.dim()
        S = shape[1] if nd >= 2 else 1

        xc = x.contiguous()
        out = torch.empty(xc.shape, dtype=torch.bool, device=xc.device)

        if S == 1:
            # Elementwise nonzero over the whole contiguous buffer (dim1 size 1).
            N = xc.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(N, BLOCK_SIZE),)
            _nz_contig_kernel[grid](xc, out, N, BLOCK_SIZE=BLOCK_SIZE)
        else:
            # General: reduce logical-AND over dim=1, replicate across keepdim axis.
            B = shape[0]
            R = 1
            for d in range(2, nd):
                R *= shape[d]
            R = int(R)
            TILE_R = 256
            grid = (B, triton.cdiv(R, TILE_R))
            _and_over_dim1_kernel[grid](xc, out, B, S, R, RPER=R, TILE_R=TILE_R)

        return self.identity(out)
