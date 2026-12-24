import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr, num_classes, height, width,
                                 BLOCK_HW: tl.constexpr):
    # Each program handles one batch element
    # x layout: (batch, num_classes, height, width) -> contiguous per class
    # out layout: (batch, height, width, num_classes)
    batch = tl.program_id(0)
    hw = height * width

    # For each class, load the entire hw vector, compute tanh, track max
    # We process hw in tiles of BLOCK_HW
    # First, compute tanh for all classes and find per-position argmax

    # Strategy: for each tile of positions, load all classes' values for those positions
    # Position p in [0, hw): x[batch, c, p] is at batch*num_classes*hw + c*hw + p
    # For a tile of positions [tile_start, tile_start+BLOCK_HW):
    #   Load a 2D block: [num_classes, BLOCK_HW]
    #   But num_classes=10, so we can use BLOCK_C=16

    BLOCK_C: tl.constexpr = 16
    for tile_start in range(0, hw, BLOCK_HW):
        pos_indices = tile_start + tl.arange(0, BLOCK_HW)
        pos_mask = pos_indices < hw
        c_indices = tl.arange(0, BLOCK_C)
        c_mask = c_indices < num_classes
        # Load x[batch, c, pos] for all c and pos in tile
        # offset = (batch * num_classes + c) * hw + pos
        offsets = (batch * num_classes + c_indices[:, None]) * hw + pos_indices[None, :]
        mask2d = c_mask[:, None] & pos_mask[None, :]
        vals = tl.load(x_ptr + offsets, mask=mask2d, other=-2.0)
        t = tl.math.tanh(vals)
        # Find argmax over c axis (axis=0)
        best_class = tl.argmax(t, axis=0)  # shape: [BLOCK_HW]
        # Write one_hot: out[batch, pos, c] for c in [0, num_classes)
        # out offset: (batch * hw + pos) * num_classes + c
        out_pos = batch * hw + pos_indices  # shape: [BLOCK_HW]
        out_c = tl.arange(0, BLOCK_C)
        # Create one_hot: [BLOCK_HW, BLOCK_C]
        one_hot = tl.where(out_c[None, :] == best_class[:, None], 1, 0)
        out_mask2d = pos_mask[:, None] & c_mask[None, :]
        out_offsets = out_pos[:, None] * num_classes + out_c[None, :]
        tl.store(out_ptr + out_offsets, one_hot, mask=out_mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch_size, height, width, num_classes), device=x.device, dtype=torch.int64)
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            BLOCK_HW=128,
        )
        return out
