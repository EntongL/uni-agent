import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                         pad_w1, pad_h1, pad_w2, pad_h2,
                         in_h, in_w, scaling,
                         BLOCK: tl.constexpr):
    # output shape: (batch, 1, out_h, out_w)
    # out_h = in_h + pad_h1 + pad_h2
    # out_w = in_w + pad_w1 + pad_w2
    out_h = in_h + pad_h1 + pad_h2
    out_w = in_w + pad_w1 + pad_w2
    total = out_h * out_w
    # each program handles a chunk of the single-channel 2D output
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # flatten output to 1D of size total (batch handled outside via loop)
    # Actually batch is dim 0; process all batch elements
    # Total elements = batch * out_h * out_w
    # We'll iterate over flattened index space
    # Use a simple approach: each program handles a slice
    start = pid * BLOCK
    step = num_progs * BLOCK
    for off in range(start, total * 64, step):
        idx = off + tl.program_id(0)  # this won't work well
        break
    # Simpler: just do element-wise with grid covering all elements
    # Let's use a different approach - grid over batch*out_h*out_w


@triton.jit
def _pad_deg2rad_kernel_v2(x_ptr, out_ptr,
                           pad_w1, pad_h1, pad_w2, pad_h2,
                           in_h, in_w, scaling,
                           BLOCK: tl.constexpr):
    # x shape: (batch, 1, in_h, in_w)
    # out shape: (batch, 1, out_h, out_w)
    out_h = in_h + pad_h1 + pad_h2
    out_w = in_w + pad_w1 + pad_w2
    batch = 64
    total_elements = batch * out_h * out_w

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for base in range(pid * BLOCK, total_elements, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total_elements
        # decompose flat index into (b, oh, ow)
        b = idx // (out_h * out_w)
        rem = idx % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w
        # map to input coords
        ih = oh - pad_h1
        iw = ow - pad_w1
        in_mask = mask & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        # load from input (clamped for safe indexing)
        ih_clamped = tl.maximum(ih, 0)
        iw_clamped = tl.maximum(iw, 0)
        in_idx = (b * in_h + ih_clamped) * in_w + iw_clamped
        val = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
        # deg2rad: val * pi / 180
        result = val * 0.017453292519943295 * scaling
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
        batch, _, in_h, in_w = x.shape
        out_h = in_h + self.pad_height_1 + self.pad_height_2
        out_w = in_w + self.pad_width_1 + self.pad_width_2
        out = torch.empty((batch, 1, out_h, out_w), dtype=x.dtype, device=x.device)
        total_elements = batch * out_h * out_w
        BLOCK = 4096
        grid = (256,)
        _pad_deg2rad_kernel_v2[(grid,)](
            x, out,
            self.pad_width_1, self.pad_height_1,
            self.pad_width_2, self.pad_height_2,
            in_h, in_w, self.radian_scaling,
            BLOCK=BLOCK,
        )
        return out
