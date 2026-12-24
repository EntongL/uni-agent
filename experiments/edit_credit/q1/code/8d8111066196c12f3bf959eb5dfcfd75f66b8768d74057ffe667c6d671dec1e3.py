import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, Hin, Win, Hout, Wout,
    RHMAX, RWMAX,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    total = N * C * Hout * Wout
    valid_elem = offs < total

    # decode flat output index (contiguous N,C,Hout,Wout, Wout fastest)
    j = offs % Wout
    i = (offs // Wout) % Hout
    c = (offs // (Wout * Hout)) % C
    n = offs // (Wout * Hout * C)

    # adaptive window bounds (floor start, ceil end)
    hs = (i * Hin) // Hout
    he = ((i + 1) * Hin + Hout - 1) // Hout
    ws = (j * Win) // Wout
    we = ((j + 1) * Win + Wout - 1) // Wout

    ncb = (n * C + c)
    acc = tl.zeros((TILE,), dtype=tl.float32)
    cnt = tl.zeros((TILE,), dtype=tl.float32)
    for dh in range(RHMAX):
        hr = hs + dh
        inrow = (dh < (he - hs))
        rowbase = (ncb * Hin + hr) * Win
        for dw in range(RWMAX):
            incol = (dw < (we - ws))
            vmask = valid_elem & inrow & incol
            addr = rowbase + ws + dw
            v = tl.load(x_ptr + addr, mask=vmask, other=0.0).to(tl.float32)
            acc += v
            cnt += vmask.to(tl.float32)

    avg = acc / cnt
    sig = 1.0 / (1.0 + tl.exp(-avg))
    tl.store(out_ptr + offs, sig.to(out_ptr.dtype.element_ty), mask=valid_elem)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N, C, Hin, Win = x.shape
        Hout = self.out_features
        Wout = self.out_features

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        RHMAX = (Hin + Hout - 1) // Hout
        RWMAX = (Win + Wout - 1) // Wout

        total = N * C * Hout * Wout
        # base tile keeps per-program pool work small for this shape
        TILE = 32
        # statically bound program count under the 65535 grid limit (no loop/min)
        if total > 65535 * TILE:
            TILE = 64
        if total > 65535 * TILE:
            TILE = 128
        if total > 65535 * TILE:
            TILE = 256
        if total > 65535 * TILE:
            TILE = 512
        nprog = (total + TILE - 1) // TILE

        _adaptive_avgpool2d_sigmoid_kernel[(nprog,)](
            x, out,
            N, C, Hin, Win, Hout, Wout,
            RHMAX, RWMAX,
            TILE=TILE,
        )
        return out
