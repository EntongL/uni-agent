import torch
import torch.nn as nn

import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (this episode):
#     x  = torch.logical_not(x)        # bool -> bool
#     x  = torch.fmod(x, mod_value)    # bool promoted to f32, fmod with scalar
#
# Input  x : torch.bool tensor (arbitrary shape)
# Output   : torch.float32 tensor, same shape
#
# Semantics elementwise, with xb in {0,1} (bool as int):
#     ln  = 1 - xb                    # logical_not
#     out = fmod(ln, mod_value)       # C-style fmod (truncation toward zero)
#
# fmod(a, b) = a - trunc(a / b) * b   (trunc toward zero; sign of result = sign of a)
# ln is always in {0,1} (>= 0), so the generic identity below is exact for this
# domain and reduces to {0 -> 0, 1 -> fmod(1, m)}.
#
# logical_not has no tl.* builtin in this build, so it is materialised as (1 - xb).
# fmod is materialised with tl.floor / tl.ceil (trunc) instead of an absent libdevice.
# ---------------------------------------------------------------------------


@triton.jit
def _logical_not_fmod_kernel(
    X8,          # *i8  contiguous view of the bool tensor (bytes 0/1), flat
    OUT,         # *f32 output, flat
    numel,       # total elements
    mod_value,   # scalar f32 divisor
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    npg = tl.num_programs(0).to(tl.int64)
    step = npg * BLOCK_SIZE

    # fixed-grid strided loop: program p handles base, base+step, base+2*step, ...
    for off0 in tl.range(base, numel, step):
        offs = off0 + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        m = offs < numel

        # load bool-as-int8 byte (0/1) -> int32
        b = tl.load(X8 + offs, mask=m, other=0).to(tl.int32)
        xb = tl.where(m, b, 0)                       # in-domain 0/1

        ln_i = 1 - xb                                 # logical_not (int)
        a = ln_i.to(tl.float32)                       # promote to f32 for fmod

        # fmod(a, mod_value) via truncation toward zero
        # a in {0,1} (>=0) here, but keep the general trunc identity exact.
        bval = mod_value
        q = a / bval
        # trunc toward zero
        tq = tl.where(q >= 0.0, tl.floor(q), tl.ceil(q))
        r = a - bval * tq
        # fmod result carries sign of a; a>=0 so r>=0 already for finite bval>0.
        # Guard a==0 -> exactly 0.0 (avoid -0.0 / fp noise).
        r = tl.where(ln_i == 0, 0.0, r)

        tl.store(OUT + offs, r, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        # mirror reference attribute (unused by forward, kept for parity)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        orig_shape = x.shape
        numel = x.numel()

        out = torch.empty(orig_shape, dtype=torch.float32, device=x.device)

        if numel == 0:
            return out

        # bool and int8 share itemsize (1 byte): reinterpret the bool storage as
        # int8 so the kernel loads clean 0/1 bytes; the logical_not + fmod compute
        # itself stays inside Triton.  This is a dtype reinterpret, not the op.
        x8 = x.view(torch.int8).view(-1)
        outf = out.view(-1)

        BLOCK_SIZE = 1024
        # fixed 256-program grid; strided loop via tl.num_programs(0) covers any numel
        NPROG = 256
        _logical_not_fmod_kernel[(NPROG,)](
            x8, outf, numel, self.mod_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
