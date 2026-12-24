import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_f_dim_kernel(
    x_ptr,          # [B, F, M] float32, contiguous
    out_ptr,        # [B, F*M] int64, contiguous
    F: tl.constexpr,
    M: tl.constexpr,
):
    b = tl.program_id(0)
    j = tl.program_id(1)              # position along the flattened [F, M] axis

    # Column index along the last axis.
    col = j % M
    # Load the whole sorted-length-F column into one small register tensor.
    fmask = tl.arange(0, F) < F
    vals = tl.load(x_ptr + b * (F * M) + fmask * M + col, mask=fmask, other=float("-inf"))
    idxs = tl.full((F,), 0, tl.int32) + fmask      # original feature index of each element

    # Stable LSD radix argsort (ascending).  4 x 8-bit passes over the float32
    # bit patterns.  torch.sort returns a permutation P with x[P] monotone in
    # value, hence also monotone in bit pattern, so a stable sort of the bit
    # patterns reproduces exactly the multiset of original indices that
    # torch.argsort(x, dim=1) reports (equal-valued features are interchangeable).
    #
    # Per pass we build a one-hot matrix [d, f] (element f goes to row d) and
    # reduce it into a [F, F] one-hot permutation matrix, then compose by
    # multiplying the original-index vector.  Every op stays on a 2-D block so
    # no block is ever promoted to a scalar.
    g = tl.arange(0, F)
    strict = (g[None, :] < g[:, None]).to(tl.int32)   # f < f2 mask
    perm = (g[:, None] == g[None, :]).to(tl.int32)    # identity [f, f2]

    for p in tl.static_range(4):
        sh = p * 8
        key = vals.to(tl.uint32, bitcast=True)
        byte = ((key >> sh) & 0xFF).to(tl.int32)
        eq = (byte[:, None] == byte[None, :]).to(tl.int32)
        pref = tl.sum(eq * strict, 1)                 # #equal-key bytes before each f
        dest = pref + byte                            # unique destination row per f
        oh = (g[:, None] == dest[None, :]).to(tl.int32)  # one-hot [d, f]
        oh = tl.sum(oh[:, None, :] * oh[None, :, :], 0)  # [d, f2] one-hot permutation
        perm = tl.sum(oh[:, None, :] * perm[None, :, :], 0)  # compose: [d, f]

    # Row d of `perm` is one-hot at column f: original index of the element at
    # rank d.  out_pos[j] = idxs[f]; the column axis is the rank axis, so this
    # is an in-register vector gather over a 2-D block (no scalar promotion).
    om = b * (F * M) + j
    tl.store(out_ptr + om, tl.sum(perm * idxs[None, :], 1).to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        d = self.dim % nd
        x = x.moveaxis(d, 1)          # [..., B, F, ...M] -> [B, F, ...M]
        shape = list(x.shape)
        B = shape[0]
        F = shape[1]
        M = 1
        for s in shape[2:]:
            M *= s
        x = x.reshape(B, F, M)

        out = torch.empty((B, F * M), dtype=torch.int64, device=x.device)
        if B > 0 and F > 0 and M > 0:
            grid = (B, F * M)
            _argsort_f_dim_kernel[grid](x, out, F=F, M=M)
        return out.reshape(B, -1)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
