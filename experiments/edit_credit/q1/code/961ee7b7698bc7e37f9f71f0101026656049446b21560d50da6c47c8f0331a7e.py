import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _tld


# ---------------------------------------------------------------------------
# Operator (reference.py):
#   x = torch.fmod(x, divisor)
#   x = torch.roll(x, shifts=shifts, dims=(0, 1))
# shifts = (s0, s1) applied to dims (0, 1) of a rank-2 tensor with shape (R, C).
#
# torch.roll:  out[i, j] = src[(i - s0) % R, (j - s1) % C],  src = fmod(x, divisor)
# Fused elementwise map for OUTPUT cell (i, j):
#     read INPUT cell ((i - s0) % R, (j - s1) % C), fmod by divisor, write out[i, j].
# Cyclic wrap keeps every source flat index in [0, R*C); only the STORE tail of
# the last partial output tile needs a bounds mask.
# fmod uses libdevice.fmod == IEEE/C fmod == torch.fmod sign/remainder semantics.
# ---------------------------------------------------------------------------


@triton.jit
def _fmod_roll_kernel(
    x_ptr,            # *fp32  (R, C) contiguous source
    out_ptr,          # *fp32  (R, C) contiguous destination
    R,                # runtime int: rows
    C,                # runtime int: cols
    s0,               # runtime int: shift dim0 (signed)
    s1,               # runtime int: shift dim1 (signed)
    divisor,          # fp32 scalar
    TOTAL,            # runtime int: R*C
    FULL_TAIL,        # constexpr bool: last output tile fully in-bounds
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)         # flat OUTPUT index (row-major)
    inb = offs < TOTAL

    # logical output coords, clamped to a valid cell on masked tail lanes so the
    # wrapped source index stays in [0, TOTAL) uniformly (values discarded below).
    i = tl.where(inb, offs, 0) // C
    j = tl.where(inb, offs, 0) % C

    si = (i - s0) % R                                # non-negative cyclic wrap
    sj = (j - s1) % C
    src_flat = si * C + sj                           # in [0, TOTAL)

    xv = tl.load(x_ptr + src_flat, mask=inb, other=0.0)
    res = _tld.fmod(xv, divisor)

    if FULL_TAIL:
        tl.store(out_ptr + offs, res)
    else:
        tl.store(out_ptr + offs, res, mask=inb)


_BLOCK = 128


def _fmod_roll(x2d, divisor_f, s0, s1):
    R = x2d.shape[0]
    C = x2d.shape[1]
    out = torch.empty((R, C), device=x2d.device, dtype=torch.float32)
    TOTAL = R * C
    grid = (triton.cdiv(TOTAL, _BLOCK),)
    FULL_TAIL = (TOTAL % _BLOCK) == 0
    _fmod_roll_kernel[grid](
        x2d, out, R, C, s0, s1, divisor_f, TOTAL,
        FULL_TAIL=FULL_TAIL, BLOCK=_BLOCK,
    )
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

        # real op (fmod + cyclic gather) fused in the Triton kernel above; fp32
        # compute path, result cast back only for non-fp32 float inputs.
        xf = x if x.dtype == torch.float32 else x.to(torch.float32)
        res = _fmod_roll(xf, d, s0, s1)
        return res if x.dtype == torch.float32 else res.to(x.dtype)
