import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_cosrow_fused_kernel(
    X1P,
    X2P,
    OP,
    INNER,
    COS_EPS,
    CB: tl.constexpr,
):
    # Exactly one resident program per output row. The program owns row pid0 of
    # the flattened (n_outer, INNER) problem; it materializes a = erf(x1) and
    # b = x2 as one masked CB tile, forms the three row reductions (dot, |a|^2,
    # |b|^2), and emits the eps-guarded cosine scalar num / (|a|*|b| + eps).
    pid0 = tl.program_id(0)
    cb = tl.arange(0, CB)
    cmask = cb < INNER
    rowg = pid0.to(tl.int64) * INNER + cb

    xa = tl.load(X1P + rowg, mask=cmask, other=0.0).to(tl.float32)
    xb = tl.load(X2P + rowg, mask=cmask, other=0.0).to(tl.float32)

    ea = tl.erf(xa)
    ea_m = tl.where(cmask, ea, 0.0)
    xb_m = tl.where(cmask, xb, 0.0)

    num = tl.sum(ea_m * xb_m)
    sa = tl.sum(ea_m * ea_m)
    sb = tl.sum(xb_m * xb_m)

    den = tl.sqrt(sa) * tl.sqrt(sb) + COS_EPS
    val = num / den
    tl.store(OP + pid0, val)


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

        # One program per output row; grid == n_outer. For this operator n_outer
        # is the leading batch extent (small, e.g. 64), far below the 65535
        # coreDim ceiling, so no grid clamping is required or performed.
        _erf_cosrow_fused_kernel[(n_outer,)](
            x1, x2, out,
            INNER,
            1e-8,
            CB=CB,
        )
        return out


def get_inputs():
    x1 = torch.randn(64, 128)
    x2 = torch.randn(64, 128)
    return [x1, x2]


def get_init_inputs():
    return []
