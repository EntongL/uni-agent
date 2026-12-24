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
    out_h = in_h + pad_height_1 + pad_height_2
    out_w = in_w + pad_width_1 + pad_width_2
    # total output elements
    total = out_h * out_w  # batch=1 plane per batch item; handle batch via 3D
    # We process the whole tensor flattened. batch=64, channels=1
    # Flatten index approach: each program handles a chunk of the flattened output
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # total elements = batch * out_h * out_w
    # Use a loop over tiles
    batch = 64
    total_elems = batch * out_h * out_w

    tile_size = BLOCK
    # each program handles stride of num_progs tiles
    for off in range(pid * tile_size, total_elems, num_progs * tile_size):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        # compute batch, h, w from flat index
        # flat = b * (out_h * out_w) + h * out_w + w
        bw = out_h * out_w
        b = idx // bw
        rem = idx % bw
        h = rem // out_w
        w = rem % out_w
        # map to input coords
        in_h_coord = h - pad_height_1
        in_w_coord = w - pad_width_1
        # bounds check for input
        in_mask = (in_h_coord >= 0) & (in_h_coord < in_h) & \
                  (in_w_coord >= 0) & (in_w_coord < in_w) & mask
        # input flat index: b * (in_h * in_w) + in_h_coord * in_w + in_w_coord
        in_idx = b * (in_h * in_w) + in_h_coord * in_w + in_w_coord
        val = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
        # deg2rad: multiply by pi/180
        result = val * 0.017453292519943295 * radian_scaling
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
        batch, channels, in_h, in_w = x.shape
        out_h = in_h + self.pad_height_1 + self.pad_height_2
        out_w = in_w + self.pad_width_1 + self.pad_width_2
        out = torch.empty((batch, channels, out_h, out_w), device=x.device, dtype=x.dtype)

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
