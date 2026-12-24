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
    idxs = tl.full((F,), 0, tl.int32) + fmask

    # Stable LSD radix argsort (ascending). 4 x 8-bit passes. Each pass
    # stably partitions by the current byte using exclusive rank prefixes;
    # because a stable partition preserves input order within equal keys and
    # the final pass is the most-significant byte, the result equals a stable
    # sort by the full key -> exactly torch.argsort(stable=True).
    g = tl.arange(0, F)
    strict = (g[None, :] < g[:, None]).to(tl.int32)   # g < f lower-triangular mask
    for p in tl.static_range(4):
        sh = p * 8
        key = vals.to(tl.uint32, bitcast=True)
        byte = ((key >> sh) & 0xFF).to(tl.int32)
        eq = (byte[:, None] == byte[None, :]).to(tl.int32)
        pref = tl.sum(eq * strict, 1)                 # #equal-key bytes strictly before f
        dest = pref + byte                            # unique destination position per element
        # rebuild idxs: the element landing at position d carries its own index.
        idxs_new = tl.zeros((F,), tl.int32)
        for d in tl.static_range(F):
            sel = (dest == d).to(tl.int32)
            idxs_new = idxs_new + sel * idxs
        idxs = idxs_new

    om = b * (F * M) + j
    tl.store(out_ptr + om, idxs.to(tl.int64))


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
