import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU + L2-normalize over dim=1 (row length R = C*H*W = 512), one program per row.
#
# BiSheng/Ascend UB model (empirically mapped over attempts 4-7):
#   * a contiguous 1-D `tl.arange` vector lowers to a single 1-D `ub_vector` whose
#     on-chip cost overflows the 1572864-bit budget for a 512-wide (2638336-bit)
#     one-shot row and even a pair of 256-wide halves (1835008-bit), but a 64-wide
#     1-D vector is safe (a per-row loop over 64-wide chunks compiled+ran, attempt 6);
#   * a 2-D block lowers to a register `v`-tensor, so its 512 elements fit with room
#     to spare (no UB overflow);
#   * `num_warps` / `maxnreg` are not effective knobs here (num_warps is unrecognised
#     on this backend; maxnreg raised a KeyError), so the layout must be fixed in IR.
#
# Strategy: hold the whole 512-wide row as a 2-D [4,128] register block (safe),
# reduce it to a single scalar norm (a scalar carries no vector UB), then emit the
# two output halves as two masked 1-D stores of width 512 with disjoint 64-wide
# active slices -- each active slice stays 64-wide (UB-safe) and the store mask
# routes each element to its correct position (linear [N,R] view of contiguous NCHW).
# No cross-program reduction, no min()-wrapped grid: grid = N (<= 65535).
@triton.jit
def _prelu_normalize_kernel(X, Y, alpha, R: tl.constexpr, T: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(0)
    base = row * R
    a = tl.load(alpha)

    # 2-D register block covering the whole row: rows = [0..T) * W + [0..W) = [0..R)
    r2 = tl.arange(0, T)[:, None] * W + tl.arange(0, W)[None, :]
    x2 = tl.load(X + base + r2)
    p2 = tl.maximum(x2, 0.0) + a * tl.minimum(x2, 0.0)

    # scalar L2 norm over the row (2-D -> scalar; no per-element vector UB)
    ss = tl.sum(p2 * p2)
    norm = tl.sqrt(ss)
    pn = p2 / norm
    pn1d = tl.reshape(pn, (R,))

    # two masked 1-D stores of width 512; disjoint 64-wide active slices (UB-safe)
    o1 = tl.arange(0, R)
    tl.store(Y + base + o1, pn1d, mask=(o1 % 128) < 64)
    tl.store(Y + base + o1, pn1d, mask=(o1 % 128) >= 64)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        alpha = self.prelu.weight
        N, C, H, W = x.shape
        r = C * H * W
        out = torch.empty_like(x)
        # 2D views so linear (row*R + col) maps to the right element; NCHW contiguous.
        _prelu_normalize_kernel[(N,)](x.view(N, r), out.view(N, r), alpha, R=r, T=r // 128, W=128)
        return out
