import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out,
                         C, HW,
                         W, HW_TOTAL,
                         TILE,
                         C_TILES: tl.constexpr,
                         TILEC: tl.constexpr,
                         ):
    """Softmax along the C (dim=1) axis after elementwise tanh.

    X has shape [N, C, H, W] with C the innermost (reduction) axis.  The C
    values for one spatial position (n, h, w) are contiguous: offset
    n*(C*HW) + h*W + w + c.  C is a multiple of TILEC, so each C row spans
    C_TILES = C // TILEC tiles.  A fixed grid of 256 programs is launched; each
    loops over a contiguous block of C-rows for coalesced access.  The C values
    of a row are gathered into one (C_TILES*TILEC) vector, masked so out-of-range
    c contribute neither to the max nor to the denominator.
    """
    pid = tl.program_id(0)

    r_start = pid * TILE
    r_end = (pid + 1) * TILE
    r_start = tl.minimum(r_start, HW_TOTAL)
    r_end = tl.minimum(r_end, HW_TOTAL)

    c0 = tl.arange(0, TILEC)
    c_mask = c0 < C
    CT = C_TILES * TILEC
    c_full = tl.arange(0, CT)
    valid_full = c_full < C

    for r in range(r_start, r_end):
        n = r // HW
        hw = r - n * HW
        h = hw // W
        w = hw - h * W
        row_base = n * C * HW + hw

        m = float('-inf')
        for ct in tl.range(0, C_TILES):
            x = tl.load(X + row_base + ct * TILEC + c0, mask=c_mask, other=float('-inf'))
            t = tl.math.tanh(x)
            m = tl.maximum(m, tl.max(t, 0))

        acc_num = tl.zeros((CT,), dtype=X.dtype.element_ty)
        acc_den = tl.zeros((CT,), dtype=X.dtype.element_ty)
        for ct in tl.range(0, C_TILES):
            x = tl.load(X + row_base + ct * TILEC + c0, mask=c_mask, other=float('-inf'))
            t = tl.math.tanh(x)
            e = tl.exp(t - m)
            e = tl.where(c_mask[None, :], e, 0.0)
            acc_num += tl.sum(e, 1)
            acc_den += tl.sum(e, 1)

        out = acc_num / acc_den
        tl.store(Out + row_base + c_full, out, mask=valid_full)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        HW = H * W
        HW_TOTAL = N * HW

        TILEC = 64 if C >= 64 else 32 if C >= 32 else 16 if C >= 16 else 8 if C >= 8 else 4
        while C % TILEC != 0:
            TILEC = max(TILEC // 2, 1)
        C_TILES = C // TILEC

        NUM_PROGS = 256
        rows_per_prog = (HW_TOTAL + NUM_PROGS - 1) // NUM_PROGS
        TILE = max(triton.next_power_of_2(int(rows_per_prog)), 1)

        _tanh_softmax_kernel[(NUM_PROGS,)](
            x, out, C, HW, W, HW_TOTAL, TILE,
            C_TILES=C_TILES, TILEC=TILEC,
        )
        return out
