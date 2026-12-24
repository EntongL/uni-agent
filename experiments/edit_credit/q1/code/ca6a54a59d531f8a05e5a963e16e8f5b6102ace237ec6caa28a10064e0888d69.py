import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_gelu_c5mirB1_kernel(
    x_ptr, op,
    C, L, Lhalf,
    K: tl.constexpr, R: tl.constexpr, CROW: tl.constexpr,
):
    n_c = tl.cdiv(C, CROW)
    n_rowb = tl.cdiv(Lhalf, R * CROW)
    NROWS: tl.constexpr = R * CROW
    RB0: tl.constexpr = K - R * CROW
    B0: tl.constexpr = K // (R * CROW)
    C0: tl.constexpr = RB0 // B0
    P0: tl.constexpr = B0 * C0 * R * CROW
    P1: tl.constexpr = (K - P0) // (R * CROW)
    n_c = tl.minimum(n_c, 1)
    G1: tl.constexpr = 1
    G0: tl.constexpr = n_rowb * n_c
    c0 = tl.program_id(0) // G1
    r0 = tl.program_id(0) % G1
    rowbase = r0 * NROWS + c0 * CROW
    rbase = tl.arange(0, NROWS)
    cbase = tl.arange(0, CROW)
    inbase = (rowbase + rbase)[:, None] * L + cbase[None, :] * Lhalf
    outbase = (rowbase + rbase)[:, None] * Lhalf + cbase[None, :] * Lhalf
    c0b0 = r0 * B0
    r1b0 = r0 * R * CROW
    P0v = P0
    P1v = P1
    r1b0v = r1b0
    inb0 = inbase
    ob0 = outbase
    for k in tl.range(0, P0v, P0v):
        xe = tl.load(x_ptr + inb0 + k)
        xo = tl.load(x_ptr + inb0 + k + 1)
        av = (xe + xo) * 0.5
        a3 = av * av * av
        th = tl.sigmoid(1.5957691216057308 * (av + 0.044715 * a3))
        tl.store(op + ob0 + k, 0.5 * av * (1.0 + th))
    if P1v > 0:
        for c in tl.range(0, n_c):
            for rb in tl.range(0, n_rowb):
                for p1 in tl.range(0, P1v, P1v):
                    xe = tl.load(x_ptr + inb0 + P0v + p1)
                    xo = tl.load(x_ptr + inb0 + P0v + p1 + 1)
                    av = (xe + xo) * 0.5
                    a3 = av * av * av
                    th = tl.sigmoid(1.5957691216057308 * (av + 0.044715 * a3))
                    tl.store(op + ob0 + P0v + p1, 0.5 * av * (1.0 + th))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        LH = L // 2
        op = torch.empty((N, C, LH), device=x.device, dtype=x.dtype)
        if N == 0 or C == 0 or LH == 0:
            return op
        for n in range(N):
            _avgpool_gelu_c5mirB1_kernel[(1,)](
                x[n], op[n], C, L, LH, K=1024, R=32, CROW=2,
            )
        return op
