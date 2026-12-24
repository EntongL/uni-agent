import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                         pad_w1, pad_h1, pad_w2, pad_h2,
                         in_h, in_w, radian_scaling,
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

    for t in range(pid, tile, num_progs):
        idx = t * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # linear index in output plane (h, w)
        oh = idx // out_w
        ow = idx % out_w
        # map to input coords
        ih = oh - pad_h1
        iw = ow - pad_w1
        in_mask = mask & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        # batch is 1, so x is (1, in_h, in_w) -> linear index ih*in_w + iw
        in_idx = ih * in_w + iw
        vals = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
        # deg2rad: x * pi / 180
        result = vals * (3.141592653589793 / 180.0) * radian_scaling
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        in_h = x.shape[2]
        in_w = x.shape[3]
        out_h = in_h + self.pad_height_1 + self.pad_height_2
        out_w = in_w + self.pad_width_1 + self.pad_width_2
        out = torch.empty((x.shape[0], 1, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 4096
        grid = (256,)
        _pad_deg2rad_kernel[grid](
            x, out,
            self.pad_width_1, self.pad_height_1, self.pad_width_2, self.pad_height_2,
            in_h, in_w, self.radian_scaling,
            BLOCK=BLOCK,
        )
        return out
