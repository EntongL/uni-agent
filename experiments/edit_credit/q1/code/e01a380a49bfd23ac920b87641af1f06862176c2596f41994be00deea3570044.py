import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_values_kernel(
    x_ptr,
    out_ptr,
    S,
    D,
    BLOCK_D: tl.constexpr,
):
    """
    x:  [B, S, D]  (S = sort_axis length, D = trailing width)
    out:[B, S, D]  float32, out[b, s, d] = the s-th smallest of the S values
    x[b, :, d] (stable ascending).  This is the sorted value sequence along
    the sort axis, i.e. the value form of torch.argsort(x, dim=S).

    One program handles one (b, d) column.  For each output position s it
    counts how many of the S values are strictly smaller, plus how many equal
    values sit at an earlier index (stable tie-break), and selects the value
    whose stable rank equals s.  S is tiny here, so the scalar loops are cheap
    and no large on-chip buffer is materialised.
    """
    b = tl.program_id(0)
    d0 = tl.program_id(1)

    offs_d = d0 * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = offs_d < D

    base = x_ptr + b * (S * D) + offs_d  # [BLOCK_D]
    obase = out_ptr + b * (S * D) + offs_d

    for s in tl.range(0, S):
        v = tl.load(base + s * D, mask=dmask)  # [BLOCK_D]
        rank = tl.zeros([BLOCK_D], dtype=tl.int32)
        for s2 in tl.range(0, S):
            v2 = tl.load(base + s2 * D, mask=dmask)
            less = (v2 < v).to(tl.int32)
            eq = (v2 == v).to(tl.int32)
            idx = tl.where(s2 < s, 1, 0)
            rank += less + eq * idx
        # select the value whose stable rank equals s
        sel = tl.where(rank == s, 1, 0)
        outv = tl.zeros([BLOCK_D], dtype=x_ptr.dtype.element_ty)
        for s2 in tl.range(0, S):
            v2 = tl.load(base + s2 * D, mask=dmask)
            outv += tl.where(sel == 1, v2, 0.0)
        tl.store(obase + s * D, outv, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        S = x.shape[self.sort_axis]
        D = 1
        for i in range(self.sort_axis + 1, ndim):
            D *= x.shape[i]
        B = 1
        for i in range(0, self.sort_axis):
            B *= x.shape[i]

        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)

        BLOCK_D = 64
        grid = (B, triton.cdiv(D, BLOCK_D))
        _sort_values_kernel[grid](x, out, S, D, BLOCK_D=BLOCK_D)

        # torch.nan_to_num parity with the reference (no-op on finite data).
        out = torch.nan_to_num(out)
        return out
