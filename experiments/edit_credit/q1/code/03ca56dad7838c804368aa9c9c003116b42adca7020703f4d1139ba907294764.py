import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one output spatial element (oh, ow) across a tile of (n, c)
    # grid: N * C * OH * OW is too large; instead iterate over (n,c) with fixed grid
    # Use fixed grid of 256 programs looping tiles
    n_per = tl.num_programs(0)
    total_n = N * C
    # loop over (n, c) pairs
    # For each (n, c), compute full output plane OH x OW
    # We'll assign each program a subset of (n, c)
    # Simple approach: grid over (n, c) tiles, each program handles one (n,c)
    # but grid must be <= 65535. N*C = 128*64 = 8192, that's fine.
    # Actually let's just use grid = N * C = 8192 programs
    n = pid // C
    c = pid % C

    x_base = x_ptr + n * C * H * W + c * H * W
    out_base = out_ptr + n * C * OH * OW + c * OH * OW

    # output is OH x OW, input is H x W, scale = OH/H = OW/W = 2
    # for output pixel (oh, ow):
    #   fh = (oh + 0.5) * H / OH - 0.5
    #   fw = (ow + 0.5) * W / OW - 0.5
    # bilinear from 4 neighbors
    # Process output in tiles of BLOCK x BLOCK
    oh_start = 0
    while oh_start < OH:
        oh_idx = oh_start + tl.arange(0, BLOCK)
        oh_mask = oh_idx < OH
        for ow_start in range(0, OW, BLOCK):
            ow_idx = ow_start + tl.arange(0, BLOCK)
            ow_mask = ow_idx < OW
            mask = oh_mask[:, None] & ow_mask[None, :]

            # compute fractional coords
            fh = (oh_idx + 0.5) * H / OH - 0.5
            fw = (ow_idx + 0.5) * W / OW - 0.5
            h0 = tl.maximum(tl.minimum(fh.to(tl.int32), H - 1), 0)
            w0 = tl.maximum(tl.minimum(fw.to(tl.int32), W - 1), 0)
            h1 = tl.minimum(h0 + 1, H - 1)
            w1 = tl.minimum(w0 + 1, W - 1)
            fh_clamped = tl.minimum(tl.maximum(fh, 0.0), float(H - 1))
            fw_clamped = tl.minimum(tl.maximum(fw, 0.0), float(W - 1))
            th = fh_clamped - h0.to(tl.float32)
            tw = fw_clamped - w0.to(tl.float32)

            # load 4 neighbors (each BLOCK x BLOCK)
            x00 = tl.load(x_base + h0[:, None] * W + w0[None, :], mask=mask, other=0.0)
            x01 = tl.load(x_base + h0[:, None] * W + w1[None, :], mask=mask, other=0.0)
            x10 = tl.load(x_base + h1[:, None] * W + w0[None, :], mask=mask, other=0.0)
            x11 = tl.load(x_base + h1[:, None] * W + w1[None, :], mask=mask, other=0.0)

            # bilinear interp
            top = x00 * (1.0 - tw[None, :]) + x01 * tw[None, :]
            bot = x10 * (1.0 - tw[None, :]) + x11 * tw[None, :]
            val = top * (1.0 - th[:, None]) + bot * th[:, None]

            # erf
            result = tl.math.erf(val)
            tl.store(out_base + oh_idx[:, None] * OW + ow_idx[None, :], result, mask=mask)
        oh_start += BLOCK


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        OH = int(H * self.scale_factor)
        OW = int(W * self.scale_factor)
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = (N * C,)
        BLOCK = 64
        _bilinear_erf_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            BLOCK=BLOCK,
        )
        return out
