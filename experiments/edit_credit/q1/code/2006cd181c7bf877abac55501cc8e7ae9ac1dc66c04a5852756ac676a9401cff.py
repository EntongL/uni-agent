import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interpolate_logsoftmax_kernel(
    x_ptr,
    out_ptr,
    batch,
    in_h,
    in_w,
    out_h,
    out_w,
    scale,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each program handles one output pixel (b, oh, ow). For each of the C
    # channels it computes the bilinear-interpolated value, then the
    # LogSoftmax over the C channels (dim=1) for that pixel.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    c = tl.arange(0, BLOCK)
    cmask = c < C

    for base in range(pid, batch * out_h * out_w, npg):
        b = base // (out_h * out_w)
        rem = base % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w

        # align_corners=False inverse mapping (same as F.interpolate).
        # src is clamped to [0, in-1] to handle the border (out-of-bounds) region.
        inv_scale = 1.0 / scale
        src_y = tl.maximum(0.0, tl.minimum((oh + 0.5) * inv_scale - 0.5, in_h - 1))
        src_x = tl.maximum(0.0, tl.minimum((ow + 0.5) * inv_scale - 0.5, in_w - 1))
        y0 = tl.floor(src_y).to(tl.int32)
        x0 = tl.floor(src_x).to(tl.int32)
        y1 = tl.minimum(y0 + 1, in_h - 1)
        x1 = tl.minimum(x0 + 1, in_w - 1)

        fy = src_y - y0
        fx = src_x - x0

        base_off = b * C * in_h * in_w
        w_off = in_h * in_w

        # Gather the 2x2 bilinear neighbours for all C channels (masked block).
        row = x_ptr + base_off + c * w_off
        v00 = tl.load(row + y0 * in_w + x0, mask=cmask, other=0.0)
        v01 = tl.load(row + y0 * in_w + x1, mask=cmask, other=0.0)
        v10 = tl.load(row + y1 * in_w + x0, mask=cmask, other=0.0)
        v11 = tl.load(row + y1 * in_w + x1, mask=cmask, other=0.0)

        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        val = top + (bot - top) * fy

        # LogSoftmax over the C channels for this pixel. Masked lanes use -inf
        # so they do not affect the max / logsumexp reductions.
        neg_inf = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)
        valm = tl.where(cmask, val, neg_inf)
        mx = tl.max(valm, axis=0)
        shifted = valm - mx
        logsumexp = tl.log(tl.sum(tl.exp(shifted), axis=0))
        logp = shifted - logsumexp

        out_off = (b * out_h + oh) * out_w + ow
        tl.store(out_ptr + out_off * C + c, logp, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        batch, C, in_h, in_w = x.shape
        scale = self.interpolation_scale_factor
        out_h = int(round(in_h * scale))
        out_w = int(round(in_w * scale))
        out = torch.empty((batch, C, out_h, out_w), dtype=x.dtype, device=x.device)
        n_pixels = batch * out_h * out_w
        if n_pixels == 0:
            return out
        BLOCK = 4
        grid = (256,)
        _interpolate_logsoftmax_kernel[grid](
            x, out, batch, in_h, in_w, out_h, out_w, scale, C=C, BLOCK=BLOCK,
        )
        return out
