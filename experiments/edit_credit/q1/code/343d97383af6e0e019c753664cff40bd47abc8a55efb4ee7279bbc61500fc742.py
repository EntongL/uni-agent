import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                         pad_width_1, pad_width_2,
                         pad_height_1, pad_height_2,
                         radian_scaling,
                         in_h, in_w,
                         BLOCK: tl.constexpr):
    # output shape: (batch, 1, out_h, out_w)
    # out_h = in_h + pad_height_1 + pad_height_2
    # out_w = in_w + pad_width_1 + pad_width_2
    out_h = in_h + pad_height_1 + pad_height_2
    out_w = in_w + pad_width_1 + pad_width_2
    total = out_h * out_w

    pid = tl.program_id(0)
    # fixed grid of 256 programs, loop tiles
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total
        # convert linear index in output to (h, w)
        h = idx // out_w
        w = idx % out_w
        # map to input coords
        in_h_coord = h - pad_height_1
        in_w_coord = w - pad_width_1
        # bounds check for input
        in_mask = (in_h_coord >= 0) & (in_h_coord < in_h) & \
                  (in_w_coord >= 0) & (in_w_coord < in_w) & mask
        # load from input (batch=0, channel=0)
        in_idx = in_h_coord * in_w + in_w_coord
        val = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
        # deg2rad: x * pi / 180
        result = val * (3.141592653589793 / 180.0) * radian_scaling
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
        out = torch.empty((x.shape[0], 1, out_h, out_w), dtype=x.dtype, device=x.device)
        BLOCK = 4096
        grid = (256,)
        _pad_deg2rad_kernel[grid](
            x, out,
            self.pad_width_1, self.pad_width_2,
            self.pad_height_1, self.pad_height_2,
            self.radian_scaling,
            in_h, in_w,
            BLOCK=BLOCK,
        )
        return out
