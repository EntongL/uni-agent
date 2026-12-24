import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fast path: uniform integer-ratio adaptive avg pool (Hin % Hout == 0, Win % Wout == 0).
# Each program handles one output row (n, c, i); reads the whole source row pair
# coalesced, then forms the Rh x Rw per-output averages and sigmoid.
@triton.jit
def _pool2d_sigmoid_row_uniform_kernel(
    x_ptr, out_ptr,
    N, C, Hout, Wout, Win, Rh, Rw,
    IBLK,          # input-row tile length (>= Win), pow2
    OBK,           # output-row tile length (>= Wout), pow2
):
    r = tl.program_id(0)          # one per (n, c, i) output row
    i = r % Hout
    t = r // Hout
    c = t % C
    n = t // C

    hs = i * Rh                    # uniform: Hout divides Hin -> hs=i*Hin//Hout=i*Rh
    ws_base = 0
    src_row0_base = ((n * C + c) * (Hout * Rh) + hs) * Win      # hs in input rows (Hin = Hout*Rh)
    dst_row_base = ((n * C + c) * Hout + i) * Wout

    # ---- load Rh source input rows fully coalesced ----
    # we gather the Rw consecutive source cols per output col j.
    # Build per-output-col source window: src col for out col j is j*Rw .. j*Rw+Rw-1
    jv = tl.arange(0, OBK)                 # output col lanes
    omask = jv < Wout
    acc = tl.zeros((OBK,), dtype=tl.float32)
    cntf = Rw.to(tl.float32)
    for rr in range(Rh):
        sb = src_row0_base + rr * Win
        for cc in range(Rw):
            col = jv * Rw + cc            # source column for this lane/output-col
            m = omask & (col < Win)
            val = tl.load(x_ptr + sb + col, mask=m, other=0.0).to(tl.float32)
            acc += val
    avg = acc / cntf
    sig = 1.0 / (1.0 + tl.exp(-avg))
    tl.store(out_ptr + dst_row_base + jv, sig.to(out_ptr.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    @staticmethod
    def _npow2(v):
        p = 1
        if v > 1:
            p = 1 << (v - 1).bit_length()
        return p

    def forward(self, x):
        x = x.contiguous()
        N, C, Hin, Win = x.shape
        Hout = self.out_features
        Wout = self.out_features

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        Rh = Hin // Hout if (Hout > 0 and Hin % Hout == 0) else 0
        Rw = Win // Wout if (Wout > 0 and Win % Wout == 0) else 0

        if Rh > 0 and Rw > 0 and Rh <= 64 and Rw <= 64:
            rows = N * C * Hout
            OBK = self._npow2(Wout)
            Rh_c = Rh
            Rw_c = Rw
            _pool2d_sigmoid_row_uniform_kernel[(rows,)](
                x, out,
                N, C, Hout, Wout, Win, Rh_c, Rw_c,
                OBK, OBK,
            )
            return out

        # ---- general adaptive fallback (exact floor/ceil windows) ----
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
            RHMAX, RWMAX,
            TILE=TILE,
        )
        return out


# General exact adaptive avg pool + sigmoid fallback (floor start / ceil end windows).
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

    j = offs % Wout
    i = (offs // Wout) % Hout
    c = (offs // (Wout * Hout)) % C
    n = offs // (Wout * Hout * C)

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
