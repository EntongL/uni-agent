import torch
import torch.nn as nn
import triton
import triton.language as tl


# General exact nn.AdaptiveAvgPool2d(out_features) + sigmoid, single fused kernel.
# RHMAX/RWMAX (max window half-extents = ceil(in/out)) are compile-time consts so the
# window loops fully unroll/prune for this shape while remaining correct for any ratio.
@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, Hin, Win, Hout, Wout,
    RHMAX: tl.constexpr, RWMAX: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    total = N * C * Hout * Wout
    valid_elem = offs < total

    # decode flat contiguous (N,C,Hout,Wout) output index (Wout fastest)
    j = offs % Wout
    i = (offs // Wout) % Hout
    c = (offs // (Wout * Hout)) % C
    n = offs // (Wout * Hout * C)

    # adaptive window bounds: floor start, ceil end
    hs = (i * Hin) // Hout
    he = ((i + 1) * Hin + Hout - 1) // Hout
    ws = (j * Win) // Wout
    we = ((j + 1) * Win + Wout - 1) // Wout

    ncbw = (n * C + c) * Hin * Win
    acc = tl.zeros((TILE,), dtype=tl.float32)
    cnt = tl.zeros((TILE,), dtype=tl.float32)
    for dh in tl.static_range(RHMAX):
        inrow = dh < (he - hs)
        hrbase = (hs + dh) * Win
        for dw in tl.static_range(RWMAX):
            incol = dw < (we - ws)
            keep = valid_elem & inrow & incol
            addr = ncbw + hrbase + ws + dw
            acc += tl.load(x_ptr + addr, mask=keep, other=0.0).to(tl.float32)
            cnt += keep.to(tl.float32)

    avg = acc / cnt
    sig = tl.where(cnt > 0, 1.0 / (1.0 + tl.exp(-avg)), 0.0)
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
        TILE = 32
        if total > 65535 * TILE:
            TILE = 64
        if total > 65535 * TILE:
            TILE = 128
        nprog = (total + TILE - 1) // TILE

        _adaptive_avgpool2d_sigmoid_kernel[(nprog,)](
            x, out,
            N, C, Hin, Win, Hout, Wout,
            RHMAX=RHMAX, RWMAX=RWMAX,
            TILE=TILE,
        )
        return out
