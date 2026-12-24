import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_then_cosrow_kernel(
    X1P,
    X2P,
    OP,
    INNER,
    COS_EPS,
    ROWS_PER_PROG,
    CB: tl.constexpr,
):
    # One resident program owns ROWS_PER_PROG consecutive rows of the flattened
    # (n_outer, INNER) problem. For each owned row it materializes a = erf(x1)
    # and b = x2 as one masked CB tile, then forms the three row reductions
    # (dot, |a|^2, |b|^2) and emits the eps-guarded cosine scalar.
    pid0 = tl.program_id(0)
    cb = tl.arange(0, CB)
    cmask = cb < INNER

    r0 = pid0 * ROWS_PER_PROG
    rbase = r0 * INNER
    for rr in tl.static_range(ROWS_PER_PROG):
        rowg = rbase + rr * INNER
        xa = tl.load(X1P + rowg + cb, mask=cmask, other=0.0).to(tl.float32)
        xb = tl.load(X2P + rowg + cb, mask=cmask, other=0.0).to(tl.float32)
        ea = tl.erf(xa)
        ea_m = tl.where(cmask, ea, 0.0)
        xb_m = tl.where(cmask, xb, 0.0)
        num = tl.sum(ea_m * xb_m)
        sa = tl.sum(ea_m * ea_m)
        sb = tl.sum(xb_m * xb_m)
        den = tl.sqrt(sa) * tl.sqrt(sb) + COS_EPS
        val = num / den
        tl.store(OP + r0 + rr, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()

        INNER = int(x1.shape[-1])
        TOT = int(x1.numel())
        n_outer = TOT // INNER

        f32 = torch.float32
        if x1.dtype != f32:
            x1 = x1.to(f32)
        if x2.dtype != f32:
            x2 = x2.to(f32)

        dev = x1.device
        out = torch.empty((n_outer,), device=dev, dtype=f32)

        CB = triton.next_power_of_2(INNER)
        if CB <= 1024:
            ROWS_PER_PROG = 1
        elif CB <= 2048:
            ROWS_PER_PROG = 2
        elif CB <= 4096:
            ROWS_PER_PROG = 4
        else:
            ROWS_PER_PROG = 8
        ROWS_PER_PROG = min(ROWS_PER_PROG, n_outer)

        nprog = (n_outer + ROWS_PER_PROG - 1) // ROWS_PER_PROG
        if nprog > 65535:
            ROWS_PER_PROG = triton.cdiv(n_outer, 65535)
            nprog = triton.cdiv(n_outer, ROWS_PER_PROG)

        _erf_then_cosrow_kernel[(nprog,)](
            x1, x2, out,
            INNER,
            1e-8,
            ROWS_PER_PROG,
            CB=CB,
        )
        return out


def get_inputs():
    x1 = torch.randn(64, 128)
    x2 = torch.randn(64, 128)
    return [x1, x2]


def get_init_inputs():
    return []
