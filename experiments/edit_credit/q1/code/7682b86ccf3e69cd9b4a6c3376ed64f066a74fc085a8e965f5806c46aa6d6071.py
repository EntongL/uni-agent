import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                         pad_w1, pad_w2, pad_h1, pad_h2,
                         radian_scaling,
                         in_h, in_w, batch,
                         BLOCK: tl.constexpr):
    out_h = in_h + pad_h1 + pad_h2
    out_w = in_w + pad_w1 + pad_w2
    total = batch * out_h * out_w

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tile = (total + BLOCK - 1) // BLOCK

    for t in range(pid, tile, num_progs):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // (out_h * out_w)
        rem = offs % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w
        ih = oh - pad_h1
        iw = ow - pad_w1
        in_mask = mask & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        in_linear = b * in_h * in_w + ih * in_w + iw
        val = tl.load(x_ptr + in_linear, mask=in_mask, other=0.0)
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
        grid = (256,)

        _pad_deg2rad_kernel[grid](
            x, out,
            self.pad_width_1, self.pad_width_2,
            self.pad_height_1, self.pad_height_2,
            self.radian_scaling,
            in_h, in_w, batch,
            BLOCK=BLOCK,
        )
        return out
