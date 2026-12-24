import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr, HW, NUM_CLASSES):
    batch = tl.program_id(0)
    # load the full class-channel slice for this batch: [NUM_CLASSES, HW]
    # HW = 28*28 = 784, NUM_CLASSES = 10
    # load as a 2D tile
    cls = tl.arange(0, 16)  # pad to power of 2 >= NUM_CLASSES
    hw = tl.arange(0, 1024)  # pad to power of 2 >= HW
    # mask for valid classes and hw
    cls_mask = cls < NUM_CLASSES
    hw_mask = hw < HW
    # x layout: [batch, num_classes, height, width] -> contiguous [batch, num_classes, HW]
    # offset for batch b, class c, hw h: b * NUM_CLASSES * HW + c * HW + h
    x_tile = tl.load(
        x_ptr + batch * NUM_CLASSES * HW + cls[:, None] * HW + hw[None, :],
        mask=cls_mask[:, None] & hw_mask[None, :],
        other=0.0,
    )
    # apply tanh
    x_tile = tl.math.tanh(x_tile)
    # find argmax over class dim (dim 0) for each hw position
    # we need argmax over classes for each spatial position
    # x_tile is [16, 1024], we want argmax over dim 0
    # Use a reduction: for each hw, find which class has max value
    # Flatten approach: compare each class against the max
    max_val = tl.max(x_tile, axis=0)  # [1024]
    # argmax: first class index where x_tile == max_val
    # Create a masked comparison
    is_max = (x_tile == max_val[None, :]) & cls_mask[:, None]  # [16, 1024]
    # Multiply by class index and take min to get first matching class
    cls_idx = cls[:, None] * is_max  # [16, 1024], 0 where not max
    # For positions where no class matches (shouldn't happen), default to 0
    argmax_idx = tl.min(cls_idx, axis=0)  # [1024]
    # Now create one-hot: out[batch, class, hw] = 1 if class == argmax_idx[hw]
    # out layout: [batch, num_classes, HW]
    # For each class c and hw h: out = 1 if c == argmax_idx[h] else 0
    one_hot = (cls[:, None] == argmax_idx[None, :]).to(x_tile.dtype)  # [16, 1024]
    # Store with mask
    tl.store(
        out_ptr + batch * NUM_CLASSES * HW + cls[:, None] * HW + hw[None, :],
        one_hot,
        mask=cls_mask[:, None] & hw_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = self.num_classes
        height, width = x.shape[2], x.shape[3]
        hw = height * width
        out = torch.empty((batch_size, num_classes, height, width), device=x.device, dtype=x.dtype)
        grid = (batch_size,)
        _tanh_one_hot_kernel[grid](x, out, hw, num_classes)
        return out
