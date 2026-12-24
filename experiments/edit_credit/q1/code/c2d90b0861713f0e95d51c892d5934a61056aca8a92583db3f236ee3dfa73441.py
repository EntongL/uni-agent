import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    X, OUT,
    B, C, H, W,
    H2, W2,
    PT, PL,
    BLOCK: tl.constexpr,
):
    # Exactly 256 programs; each walks its share of the (b, c, h2) rows and
    # tiles the padded width axis.  256 keeps the launch grid below the
    # 65535 coreDim ceiling without wrapping the grid size in min().
    pid = tl.program_id(0)
    nprg = tl.num_programs(0)
    n_rows = B * C * H2
    row_start = (n_rows // nprg) * pid
    row_stop = (n_rows // nprg) * (pid + 1)
    if pid == nprg - 1:
        row_stop = n_rows

    for row in range(row_start, row_stop):
        h2 = row % H2
        bc = row // H2
        b = bc // C
        c = bc % C

        src_h = h2 - PT

        # F.pad(x, value) with value = (top, bottom, left, right) ->
        # (left, right, top, bottom); it inserts 0.0 in the padding region.
        for ws in range(0, W2, BLOCK):
            w2 = ws + tl.arange(0, BLOCK)
            wmask = w2 < W2
            src_w = w2 - PL
            valid = wmask & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

            in_off = ((b * C + c) * H + src_h) * W + src_w
            xpad = tl.load(X + in_off, mask=valid, other=0.0)

            # torch.sign on the float32 padded value: x>0 -> 1, x<0 -> -1,
            # otherwise (0, -0, nan) -> 0.  No arithmetic on xpad (no +0/-0),
            # so this is elementwise-identical to the reference.
            sgn = tl.where(xpad > 0, 1.0, tl.where(xpad < 0, -1.0, 0.0))
            val = tl.where(valid, sgn, 0.0)

            out_off = ((b * C + c) * H2 + h2) * W2 + w2
            tl.store(OUT + out_off, val, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        # F.pad(x, value) with value = (top, bottom, left, right) for a 4D tensor.
        self.PT = int(value[0])
        self.PB = int(value[1])
        self.PL = int(value[2])
        self.PR = int(value[3])

    def forward(self, x):
        B, C, H, W = x.shape
        PT, PB, PL, PR = self.PT, self.PB, self.PL, self.PR
        H2 = H + PT + PB
        W2 = W + PL + PR
        out = torch.empty((B, C, H2, W2), dtype=torch.float32, device=x.device)
        BLOCK = 1
        while BLOCK < W2:
            BLOCK *= 2
        _pad_sign_kernel[(256,)](
            x, out,
            B, C, H, W,
            H2, W2,
            PT, PL,
            BLOCK=BLOCK,
        )
        return out
