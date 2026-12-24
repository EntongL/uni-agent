import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_kernel(X, Y, numel, div_scalar, BLOCK_SIZE: tl.constexpr):
    # torch.fmod(a, b) == C fmod(a,b) == a - b*trunc(a/b); trunc toward 0.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(X + offs, mask=mask)
    q = xv / div_scalar
    # trunc(q) toward zero == floor for q>=0 else ceil(q)
    tq = tl.where(q >= 0.0, tl.floor(q), tl.ceil(q))
    res = xv - div_scalar * tq
    tl.store(Y + offs, res, mask=mask)


@triton.jit
def _fmod_roll_kernel(
    SRC, DST,
    R, C,
    s0, s1,
    BLOCK_SIZE: tl.constexpr,
):
    # SRC : (R, C) row-major contiguous = fmod result (flattened view)
    # DST : (R, C) row-major contiguous output
    # torch.roll semantics over dims (0,1) with shifts (s0, s1):
    #   out[i, j] = SRC[(i - s0) mod R, (j - s1) mod C]   (floored modulo)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * C
    mask = offs < total

    i = offs // C
    j = offs % C

    # floored modulo of possibly-negative numerator by positive denom:
    #   flmod(a, m) = a - m * floor(a / m)
    a_i = i - s0
    a_j = j - s1
    fi = tl.floor(a_i.to(tl.float32) / R.to(tl.float32))
    fj = tl.floor(a_j.to(tl.float32) / C.to(tl.float32))
    src_i = a_i - fi.to(a_i.dtype) * R
    src_j = a_j - fj.to(a_j.dtype) * C

    src_lin = src_i * C + src_j
    val = tl.load(SRC + src_lin, mask=mask)
    tl.store(DST + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape

        if x.dim() == 2:
            R, C = int(shape[0]), int(shape[1])
        else:
            # Reference rolls only dims (0,1); fold remaining dims into C and
            # re-expand at the end so the 2D gather stays correct for the (0,1)
            # pair while preserving overall element order for trailing axes.
            R = int(shape[0])
            C = 1
            for d in shape[1:]:
                C *= int(d)

        numel = R * C
        dev = x.device
        dt = x.dtype

        div_in = self.divisor
        if torch.is_tensor(div_in):
            div_scalar = float(div_in.detach().reshape(-1)[0].item())
        else:
            div_scalar = float(div_in)

        sh0 = int(self.shifts[0])
        sh1 = int(self.shifts[1])

        src2d = x.reshape(R, C).contiguous()
        src_flat = src2d.reshape(numel)

        stage = torch.empty((numel,), dtype=dt, device=dev)
        BLOCK_F = 128
        _fmod_kernel[(triton.cdiv(numel, BLOCK_F),)](
            src_flat, stage, numel, div_scalar, BLOCK_SIZE=BLOCK_F)

        out2d = torch.empty((R, C), dtype=dt, device=dev)
        BLOCK_G = 128
        _fmod_roll_kernel[(triton.cdiv(numel, BLOCK_G),)](
            stage, out2d, R, C, sh0, sh1, BLOCK_SIZE=BLOCK_G)

        if x.dim() == 2:
            return out2d
        return out2d.reshape(shape)
