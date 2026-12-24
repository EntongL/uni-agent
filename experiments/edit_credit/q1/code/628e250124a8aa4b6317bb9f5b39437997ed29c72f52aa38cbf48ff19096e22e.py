import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                         batch_size, in_h, in_w,
                         pad_w1, pad_w2, pad_h1, pad_h2,
                         radian_scaling,
                         out_h, out_w,
                         BLOCK: tl.constexpr):
    # out shape: (batch_size, 1, out_h, out_w)
    # in  shape: (batch_size, 1, in_h, in_w)
    pid = tl.program_id(0)
    # total output elements per batch = out_h * out_w
    # flatten output over (h, w)
    total = out_h * out_w
    # each program handles a chunk of the flattened output
    num_progs = tl.num_programs(0)
    # global flat index range for this program
    # We loop over tiles of size BLOCK across the full output tensor
    # Full output size = batch_size * total
    full_size = batch_size * total

    # Compute start offset for this program
    # Distribute work: each program handles elements starting at pid * BLOCK
    # and stepping by num_progs * BLOCK
    offset = pid * BLOCK
    step = num_progs * BLOCK

    while offset < full_size:
        # flat index in [0, full_size)
        idx = tl.arange(0, BLOCK) + offset
        mask = idx < full_size

        # decompose flat index into (batch, h, w)
        batch_idx = idx // total
        rem = idx % total
        h_idx = rem // out_w
        w_idx = rem % out_w

        # source coordinates (un-pad)
        src_h = h_idx - pad_h1
        src_w = w_idx - pad_w1

        # valid source region
        valid = (src_h >= 0) & (src_h < in_h) & (src_w >= 0) & (src_w < in_w) & mask

        # load from input: x[batch_idx, 0, src_h, src_w]
        # input flat index: batch_idx * in_h * in_w + src_h * in_w + src_w
        in_flat = batch_idx * in_h * in_w + src_h * in_w + src_w
        vals = tl.load(x_ptr + in_flat, mask=valid, other=0.0)

        # deg2rad: x * pi / 180
        result = vals * (3.141592653589793 / 180.0) * radian_scaling

        # store to output
        tl.store(out_ptr + idx, result, mask=mask)

        offset += step


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        batch_size, _, in_h, in_w = x.shape
        out_h = in_h + self.pad_height_1 + self.pad_height_2
        out_w = in_w + self.pad_width_1 + self.pad_width_2
        out = torch.empty((batch_size, 1, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 4096
        grid = (256,)

        _pad_deg2rad_kernel[grid](
            x, out,
            batch_size, in_h, in_w,
            self.pad_width_1, self.pad_width_2,
            self.pad_height_1, self.pad_height_2,
            self.radian_scaling,
            out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
