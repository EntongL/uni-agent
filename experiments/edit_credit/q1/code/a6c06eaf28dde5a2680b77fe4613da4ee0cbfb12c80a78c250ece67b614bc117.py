import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_bucketize_kernel(
    x_ptr, out_ptr, boundaries_ptr,
    batch, in_channels, height, width,
    upscale, num_boundaries, total,
    BLOCK: tl.constexpr,
):
    out_channels = in_channels // (upscale * upscale)
    out_h = height * upscale
    out_w = width * upscale

    bidx = tl.arange(0, BLOCK)
    bmask = bidx < num_boundaries
    bounds = tl.load(boundaries_ptr + bidx, mask=bmask, other=1e30)

    num_progs = tl.num_programs(0)
    for base in range(0, total, num_progs * BLOCK):
        offs = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total

        ow = offs % out_w
        tmp = offs // out_w
        oh = tmp % out_h
        tmp = tmp // out_h
        oc = tmp % out_channels
        b = tmp // out_channels

        ih = oh // upscale
        iw = ow // upscale
        r = oh % upscale
        s = ow % upscale
        c = oc * upscale + r * upscale + s

        in_idx = ((b * in_channels + c) * height + ih) * width + iw
        val = tl.load(x_ptr + in_idx, mask=mask, other=0.0)

        result = tl.sum((bounds[None, :] < val[:, None]).to(tl.int32), axis=1)

        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, boundaries):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.boundaries = torch.tensor(boundaries, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        batch, in_channels, height, width = x.shape
        upscale = self.upscale_factor
        out_channels = in_channels // (upscale * upscale)
        out_h = height * upscale
        out_w = width * upscale
        out = torch.empty((batch, out_channels, out_h, out_w), dtype=torch.int64, device=x.device)
        total = batch * out_channels * out_h * out_w
        BLOCK = 1024
        grid = (256,)
        _pixel_shuffle_bucketize_kernel[grid](
            x, out, self.boundaries,
            batch, in_channels, height, width,
            upscale, self.boundaries.shape[0], total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
