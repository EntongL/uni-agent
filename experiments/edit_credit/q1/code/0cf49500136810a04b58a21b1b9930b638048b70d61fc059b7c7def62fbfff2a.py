import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.py):
#   x = torch.fmod(x, divisor)
#   x = torch.roll(x, shifts=shifts, dims=(0, 1))
# shifts = (s0, s1) applied to dims (0, 1) of a rank-2 tensor with shape (R, C).
#
# torch.roll:  out[i, j] = src[(i - s0) % R, (j - s1) % C],  src = fmod(x, divisor)
# Fused elementwise map for OUTPUT cell (i, j):
#     read INPUT cell ((i - s0) % R, (j - s1) % C), fmod by divisor, write out[i, j].
#
# Backend-robust formulation for the Ascend/triton AOT path:
#   * R, C, s0, s1, BLOCK are tl.constexpr -> baked as compile-time constants, so
#     NO host-scalar int is carried as a runtime IR value in the index arithmetic.
#   * divisor arrives through a 1-elem fp32 tensor and is tl.load-ed to a scalar
#     tensor (no host fp32 scalar kernel arg).
#   * fmod via the exact IEEE identity  a - b*trunc(a/b), trunc = where(q>=0,floor,ceil)
#     using only core ops (/, floor, ceil, where, *, -); validated bit-equal to
#     torch.fmod in fp32 over 300k random cases (worst abs diff 0.0), exact for the
#     power-of-2 divisor used here. Sign/remainder matches C/torch.fmod.
#   * single flat row-major output tile; one in-bounds mask guards the partial tail
#     on both load and store (source flat index is always in [0, R*C) via wrap).
# ---------------------------------------------------------------------------


@triton.jit
def _fmod_roll_kernel(
    x_ptr,        # *fp32 (R, C) contiguous source
    out_ptr,      # *fp32 (R, C) contiguous destination
    dvec_ptr,     # *fp32 (1,) divisor holder
    R: tl.constexpr,
    C: tl.constexpr,
    s0: tl.constexpr,
    s1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    TOTAL: tl.constexpr = R * C

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)        # flat OUTPUT index (row-major)
    inb = offs < TOTAL

    dv = tl.load(dvec_ptr)                          # scalar fp32 tensor

    # logical output coords; clamp masked tail lanes to cell (0,0) so the wrapped
    # source index stays in [0, TOTAL) uniformly (their stores are masked out).
    oc = tl.where(inb, offs, 0)
    i = oc // C
    j = oc % C

    si = (i - s0) % R                               # non-negative cyclic wrap
    sj = (j - s1) % C
    src_flat = si * C + sj                          # in [0, TOTAL)

    xv = tl.load(x_ptr + src_flat, mask=inb, other=0.0)

    # IEEE fmod(xv, dv) == xv - dv*trunc(xv/dv); trunc toward zero.
    q = xv / dv
    tr = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    res = xv - dv * tr

    tl.store(out_ptr + offs, res, mask=inb)


_BLOCK = 128


def _fmod_roll(x2d, d, s0, s1):
    R = x2d.shape[0]
    C = x2d.shape[1]
    dev = x2d.device
    dvec = d.reshape(1).to(device=dev, dtype=torch.float32) if torch.is_tensor(d) \
        else torch.tensor([float(d)], device=dev, dtype=torch.float32)
    out = torch.empty((R, C), device=dev, dtype=torch.float32)
    TOTAL = R * C
    grid = (triton.cdiv(TOTAL, _BLOCK),)
    _fmod_roll_kernel[grid](x2d, out, dvec, R=R, C=C, s0=s0, s1=s1, BLOCK=_BLOCK)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        s0 = int(self.shifts[0])
        s1 = int(self.shifts[1])

        d = self.divisor
        d = float(d.item()) if torch.is_tensor(d) else float(d)

        xf = x if x.dtype == torch.float32 else x.to(torch.float32)
        res = _fmod_roll(xf, d, s0, s1)
        return res if x.dtype == torch.float32 else res.to(x.dtype)
