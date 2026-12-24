import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_eq_fused_kernel(
    X, OUT,
    H, W, OH, OW,
    rH, rW,
    NC,
    ROWS_PER_PROG,
    BLOCK_W: tl.constexpr,
):
    # one program handles one (nc, output-row-block) and loops all OW in W-tiles.
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)

    xbase = X + pid_nc.to(tl.int64) * (H * W)
    obase = OUT + pid_nc.to(tl.int64) * (OH * OW)

    oh_start = pid_oh * ROWS_PER_PROG

    # precompute per-row vertical sampling constants for this row block
    # we process rows one at a time to keep index tensors 1D and cheap
    for rr in tl.range(0, ROWS_PER_PROG):
        oh = oh_start + rr
        if oh < OH:
            src_h = (oh + 0.5).to(tl.float32) * rH - 0.5
            h0f = tl.floor(src_h)
            h0i = h0f.to(tl.int32)
            h1i = h0i + 1
            h0c = tl.maximum(tl.minimum(h0i, H - 1), 0)
            h1c = tl.maximum(tl.minimum(h1i, H - 1), 0)
            wh = (src_h - h0f).to(tl.float32)
            wh0 = 1.0 - wh

            row0_ptr = xbase + h0c.to(tl.int64) * W
            row1_ptr = xbase + h1c.to(tl.int64) * W
            orow_ptr = obase + oh.to(tl.int64) * OW

            for ow0 in tl.range(0, OW, BLOCK_W):
                owv = ow0 + tl.arange(0, BLOCK_W)
                owm = owv < OW

                src_w = (owv + 0.5).to(tl.float32) * rW - 0.5
                w0f = tl.floor(src_w)
                w0i = w0f.to(tl.int32)
                w1i = w0i + 1
                w0c = tl.maximum(tl.minimum(w0i, W - 1), 0)
                w1c = tl.maximum(tl.minimum(w1i, W - 1), 0)
                ww = (src_w - w0f).to(tl.float32)
                ww0 = 1.0 - ww

                a00 = tl.load(row0_ptr + w0c.to(tl.int64), mask=owm, other=0.0)
                a01 = tl.load(row0_ptr + w1c.to(tl.int64), mask=owm, other=0.0)
                a10 = tl.load(row1_ptr + w0c.to(tl.int64), mask=owm, other=0.0)
                a11 = tl.load(row1_ptr + w1c.to(tl.int64), mask=owm, other=0.0)

                top = a00 * ww0 + a01 * ww
                bot = a10 * ww0 + a11 * ww
                val = top * wh0 + bot * wh

                eq = (val == val) & (val == val)
                tl.store(orow_ptr + owv.to(tl.int64), eq, mask=owm)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        sf = self.scale_factor
        OH = int(round(H * sf))
        OW = int(round(W * sf))
        NC = N * C

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.bool)
        if OH <= 0 or OW <= 0:
            return out

        rH = (H - 1) / (OH - 1) if OH > 1 else 0.0
        rW = (W - 1) / (OW - 1) if OW > 1 else 0.0

        BLOCK_W = 128
        # choose rows-per-program so total programs stay moderate and each does real work
        ROWS_PER_PROG = 1
        n_oh_blocks = triton.cdiv(OH, ROWS_PER_PROG)
        grid = (NC, n_oh_blocks)
        _bilinear_eq_fused_kernel[grid](
            x, out, H, W, OH, OW, rH, rW, NC, ROWS_PER_PROG,
            BLOCK_W=BLOCK_W,
        )
        return out
