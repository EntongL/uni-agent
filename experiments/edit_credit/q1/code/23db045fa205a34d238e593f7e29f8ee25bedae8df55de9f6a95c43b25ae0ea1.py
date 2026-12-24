import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                         pad_w1, pad_h1, pad_w2, pad_h2,
                         radian_scaling,
                         in_h, in_w,
                         BLOCK: tl.constexpr):
    # output shape: (batch, 1, out_h, out_w)
    # out_h = in_h + pad_h1 + pad_h2
    # out_w = in_w + pad_w1 + pad_w2
    out_h = in_h + pad_h1 + pad_h2
    out_w = in_w + pad_w1 + pad_w2
    total = out_h * out_w

    pid = tl.program_id(0)
    # fixed grid of 256 programs, loop tiles with num_programs
    num_progs = tl.num_programs(0)
    tile = (total + BLOCK - 1) // BLOCK

    for t in range(pid * num_progs, tile, num_progs):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        # linear index in output plane
        oh = offs // out_w
        ow = offs % out_w
        # map to input coords
        ih = oh - pad_h1
        iw = ow - pad_w1
        in_mask = mask & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        # input is (batch, 1, in_h, in_w); batch=0 plane only for this elementwise
        # actually batch dim: we process per-batch; here handle full tensor
        # x_ptr is (batch, 1, in_h, in_w)
        # linear input index for batch b: b * in_h * in_w + ih * in_w + iw
        # We handle all batches: total includes batch dim
        # Recompute: total should be batch * out_h * out_w
        # Let's just do batch=0 approach won't work; handle full
        # Actually let's flatten: use full 4D
        # For simplicity, process element by element with full indexing
        # batch index
        # total_elements = batch * out_h * out_w
        # We'll pass batch as well
        # For now, assume we handle the full tensor via linear indexing
        # input linear: for output linear index `offs` in (batch, out_h, out_w):
        # b = offs // (out_h * out_w)
        # rem = offs % (out_h * out_w)
        # oh = rem // out_w
        # ow = rem % out_w
        b = offs // (out_h * out_w)
        rem = offs % (out_h * out_w)
        oh2 = rem // out_w
        ow2 = rem % out_w
        ih2 = oh2 - pad_h1
        iw2 = ow2 - pad_w1
        in_mask2 = mask & (ih2 >= 0) & (ih2 < in_h) & (iw2 >= 0) & (iw2 < in_w)
        in_linear = b * in_h * in_w + ih2 * in_w + iw2
        val = tl.load(x_ptr + in_linear, mask=in_mask2, other=0.0)
        # deg2rad: x * pi / 180
        result = val * 0.017453292519943295 * radian_scaling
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
        batch = x.shape[0]
        in_h = x.shape[2]
        in_w = x.shape[3]
        out_h = in_h + self.pad_height_1 + self.pad_height_2
        out_w = in_w + self.pad_width_1 + self.pad_width_2
        out = torch.zeros(batch, 1, out_h, out_w, device=x.device, dtype=x.dtype)

        BLOCK = 4096
        total = batch * out_h * out_w
        grid = (256,)

        _pad_deg2rad_kernel[grid](
            x, out,
            self.pad_width_1, self.pad_height_1,
            self.pad_width_2, self.pad_height_2,
            self.radian_scaling,
            in_h, in_w,
            BLOCK=BLOCK,
        )
        return out
