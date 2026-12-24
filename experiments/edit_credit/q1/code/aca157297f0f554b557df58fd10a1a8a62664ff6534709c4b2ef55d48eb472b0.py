import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                         pad_width_1, pad_width_2,
                         pad_height_1, pad_height_2,
                         radian_scaling,
                         in_height, in_width,
                         BLOCK: tl.constexpr):
    # input x shape: [batch, 1, in_height, in_width]
    # output shape: [batch, 1, in_height + pad_height_1 + pad_height_2,
    #                in_width + pad_width_1 + pad_width_2]
    out_height = in_height + pad_height_1 + pad_height_2
    out_width = in_width + pad_width_1 + pad_width_2
    total_out = out_height * out_width

    pid = tl.program_id(0)
    # flat index range for this program
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < total_out

    # convert flat out index to (oh, ow)
    oh = offs // out_width
    ow = offs % out_width

    # map to input coords
    ih = oh - pad_height_1
    iw = ow - pad_width_1

    # inside input region?
    inside = (ih >= 0) & (ih < in_height) & (iw >= 0) & (iw < in_width)

    # load input value where inside, else 0 (pad value)
    # input flat index: batch=0, channel=0 -> ih * in_width + iw
    in_flat = ih * in_width + iw
    in_flat_safe = tl.where(inside, in_flat, 0)
    vals = tl.load(x_ptr + in_flat_safe, mask=inside & mask, other=0.0)

    # deg2rad: x * pi / 180
    result = vals * (3.141592653589793 / 180.0) * radian_scaling

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        batch, channel, in_height, in_width = x.shape
        out_height = in_height + self.pad_height_1 + self.pad_height_2
        out_width = in_width + self.pad_width_1 + self.pad_width_2
        out = torch.zeros((batch, 1, out_height, out_width),
                          device=x.device, dtype=x.dtype)
        # For batch=1, channel=1 case (the expected case)
        # We handle batch=1 here; for general batch we'd need more work
        # But the reference has batch_size=64, so we need to handle that
        # Let's redo: process each batch element
        # Actually, let's just flatten and handle all batches
        # Total output elements: batch * 1 * out_height * out_width
        total_out = batch * out_height * out_width
        BLOCK = 4096
        grid = (256,)
        _pad_deg2rad_batched_kernel[grid](
            x, out,
            self.pad_width_1, self.pad_width_2,
            self.pad_height_1, self.pad_height_2,
            self.radian_scaling,
            in_height, in_width,
            batch,
            BLOCK=BLOCK,
        )
        return out


@triton.jit
def _pad_deg2rad_batched_kernel(x_ptr, out_ptr,
                                 pad_width_1, pad_width_2,
                                 pad_height_1, pad_height_2,
                                 radian_scaling,
                                 in_height, in_width,
                                 batch,
                                 BLOCK: tl.constexpr):
    out_height = in_height + pad_height_1 + pad_height_2
    out_width = in_width + pad_width_1 + pad_width_2
    plane_size = out_height * out_width
    total_out = batch * plane_size

    num_progs = tl.num_programs(0)
    prog_id = tl.program_id(0)

    for tile_idx in range(prog_id, total_out, num_progs * BLOCK):
        start = tile_idx * BLOCK
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_out

        # convert flat out index to (b, oh, ow)
        b = offs // plane_size
        rem = offs % plane_size
        oh = rem // out_width
        ow = rem % out_width

        # map to input coords
        ih = oh - pad_height_1
        iw = ow - pad_width_1

        inside = (ih >= 0) & (ih < in_height) & (iw >= 0) & (iw < in_width)

        # input flat index: b * in_height * in_width + ih * in_width + iw
        in_flat = b * in_height * in_width + ih * in_width + iw
        in_flat_safe = tl.where(inside, in_flat, 0)
        vals = tl.load(x_ptr + in_flat_safe, mask=inside & mask, other=0.0)

        result = vals * (3.141592653589793 / 180.0) * radian_scaling

        tl.store(out_ptr + offs, result, mask=mask)
