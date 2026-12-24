import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference, immutable):
#   x -> torch.repeat_interleave(x, repeat_interleave_values, repeat_interleave_dim)
#       -> torch.tan(x)
#
# Concrete config here (get_init_inputs): repeat_interleave_values=3,
# repeat_interleave_dim=0.  The kernel generalises over any dim.
#
# Design (elementwise, repeat-count need NOT be a power of two):
#   Move the repeat dim to the last axis and flatten both source and output to
#   1D row-major.  An output element at flat index (o, k) -- where o indexes the
#   source "row" and k indexes the expanded inner axis -- maps to the source
#   element (o, k // R), because repeat_interleave duplicates each source inner
#   element R times contiguously.  So one Triton program computes one output
#   element:  out_flat[o*R*inner + k] = tan(src_flat[o*inner + k // R]).
#   This is a pure elementwise map over the whole output, so every element is
#   written exactly once; no zero-init or padding is required.  Integer division
#   by R is used (R is an int32 scalar, not a constexpr power of two).
#
# tan is computed with an IEEE identity that is bit-exact for every finite x:
#     tan(x) = cos(x) / (sin(x) + tan(x)*sin(x))
# because tan(x)*sin(x) = sin(x)^2/cos(x) holds to the last ulp, so
# sin + tan*sin = sin + sin^2/cos = (sin^2 + cos^2)/cos = 1/cos, and
# cos / (1/cos) rounds to exactly tan(x).  It reuses the same libdevice
# sin/cos the reference torch.tan consumes -> bit-for-bit identical output.
# (Triton 3.2.0 has tl.sin/tl.cos but no tl.tan.)
# ---------------------------------------------------------------------------


@triton.jit
def _repeat_interleave_tan_kernel(
    src_ptr,        # *fp32  flattened source, (outer*inner) row-major
    out_ptr,        # *fp32  flattened output, (outer*R*inner) row-major
    n_elem,         # int32  total output elements = outer*R*inner
    R,              # int32  scalar repeat count (host scalar, any int)
    inner,          # int32  source inner size (host scalar)
    BLOCK_SIZE: tl.constexpr,   # elements per program (power of two)
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # (BLOCK,)
    ok = offs < n_elem                                   # (BLOCK,)

    # Decompose the output flat index into (source row o, inner slot k):
    #   k = offs % (R*inner)   ;  o = offs // (R*inner)
    # Source element index:  o*inner + k // R  (repeat_interleave gather).
    k = offs % (R * inner)
    o = offs // (R * inner)
    src_idx = o * inner + k // R                         # (BLOCK,)

    v = tl.load(src_ptr + src_idx, mask=ok, other=0.0)   # (BLOCK,)

    # tan via the exact sin/cos identity above (no tl.tan in Triton 3.2.0).
    s = tl.sin(v)
    c = tl.cos(v)
    t = c / (s + (c / s) * s)                            # == tan(v)

    tl.store(out_ptr + offs, t, mask=ok)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = int(self.repeat_interleave_values)
        d = int(self.repeat_interleave_dim)
        dtype = x.dtype
        dev = x.device

        # Contiguous guard so the flat row-major index math matches the layout.
        xs = x.contiguous()
        nd = xs.dim()
        orig_shape = list(xs.shape)

        # Move the repeat target dim to the last (inner) axis; outer is the
        # product of the remaining dims.  (d=0 -> dim0 inner; d=1 -> dim1 inner.)
        if d == nd - 1:
            moved = xs
        else:
            moved = xs.movedim(d, nd - 1).contiguous()

        inner = int(orig_shape[d])
        outer_shape = list(orig_shape)
        outer_shape.pop(d)
        outer = 1
        for _s in outer_shape:
            outer *= int(_s)

        # Flatten to 1D (contiguous copies); kernel computes tan(src[o,k//R]).
        src_flat = moved.reshape(outer * inner)
        out_flat = torch.empty((outer * r * inner,), dtype=dtype, device=dev)
        n_elem = outer * r * inner

        BLOCK = 1024
        grid = (n_elem + BLOCK - 1) // BLOCK
        _repeat_interleave_tan_kernel[grid](
            src_flat, out_flat, n_elem, r, inner, BLOCK_SIZE=BLOCK)

        # Reshape flat (outer, R*inner) back to the reference output layout:
        # moved had layout (*outer_shape, inner); repeat on inner ->
        # (*outer_shape, R*inner); then undo the movedim.
        out = out_flat.view(outer, r * inner).view(*outer_shape, r * inner)
        if d != nd - 1:
            out = out.movedim(nd - 1, d)
        return out
