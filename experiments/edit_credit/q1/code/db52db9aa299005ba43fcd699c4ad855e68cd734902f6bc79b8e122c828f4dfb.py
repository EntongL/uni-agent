import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr, num_classes, height, width):
    batch = tl.program_id(0)
    # x is (batch, num_classes, height, width), contiguous
    # For this batch, compute tanh over all elements, find argmax over dim=1
    # x[batch, c, h, w] is at offset batch * num_classes * height * width + c * height * width + h * w
    base = batch * num_classes * height * width
    plane_size = height * width  # 784

    # Load all num_classes planes, compute tanh, track argmax over classes
    # num_classes=10, plane_size=784 -> total 7840 elements per batch
    # We process element-by-element across the plane, tracking per-class max
    # Strategy: load each class plane, compute tanh, find max in that plane,
    # then compare across classes.
    # Actually argmax is over dim=1 (classes), so for each (h,w) position,
    # we need the class c that maximizes tanh(x[batch,c,h,w]).
    # Since tanh is monotonic, argmax of tanh(x) == argmax of x.
    # So we just need argmax over dim=1 of the original x.

    # For each (h,w) position, find which class has the max value
    # Output is one_hot: out[batch, num_classes] where out[batch, argmax_class] = 1

    # Load all classes for all (h,w) positions
    # x[batch, :, h, w] for a fixed (h,w) is strided by height*width
    # Let's process all (h,w) positions at once using a 2D approach

    # Load the full batch slice: (num_classes, height*width)
    # offset for element (c, idx) where idx in [0, height*width):
    # base + c * plane_size + idx
    cols = tl.arange(0, 8192)  # will mask to plane_size
    mask_cols = cols < plane_size

    # Load all num_classes rows at once: shape (num_classes, plane_size)
    # But num_classes=10, so we can do a 2D load
    rows = tl.arange(0, 16)  # power of 2 >= num_classes
    mask_rows = rows < num_classes

    # 2D load: (num_classes_padded, plane_size_padded)
    # offset = base + row * plane_size + col
    offsets = base + rows[:, None] * plane_size + cols[None, :]
    mask = mask_rows[:, None] & mask_cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=float('-inf'))

    # argmax over dim=0 (classes)
    max_val = tl.max(x, axis=0)
    # Find which class has the max
    # For each column, find the row index where x == max_val
    # Use argmax approach
    is_max = (x == max_val[None, :]) & mask_rows[:, None]
    # Get the first matching row index
    # Sum of row indices where is_max is true (only one should be true per column)
    argmax_class = tl.sum(tl.where(is_max, rows[:, None], 0), axis=0)

    # Write one_hot output: out[batch, num_classes]
    # out[batch, c] = 1 if c == argmax_class, else 0
    out_cols = tl.arange(0, 16)
    out_mask = out_cols < num_classes
    # For each (h,w) position, the argmax_class is the same regardless of (h,w)
    # Wait - argmax is over dim=1, so for EACH (h,w) position we get a potentially
    # different argmax class. But the output is one_hot of shape (batch, num_classes).
    # Looking at reference: x.argmax(dim=1) gives shape (batch, height, width)
    # Then F.one_hot of that gives (batch, height, width, num_classes)
    # Wait, let me re-read the reference.

    # Reference:
    # x = self.tanh(x)  # (batch, num_classes, height, width)
    # x = F.one_hot(x.argmax(dim=1), num_classes=self.num_classes)
    # x.argmax(dim=1) has shape (batch, height, width)
    # F.one_hot of that has shape (batch, height, width, num_classes)

    # So the output is (batch, height, width, num_classes), not (batch, num_classes)!
    # Let me redo this.

    # out[batch, h, w, c] = 1 if c == argmax_class(h,w), else 0
    # out offset: batch * height * width * num_classes + (h * width + w) * num_classes + c

    # argmax_class is computed per (h,w) position, shape (plane_size,)
    # We need to write for each (h,w) position a one_hot vector of size num_classes

    # out_offset for (batch, idx, c) where idx = h*width+w:
    # batch * plane_size * num_classes + idx * num_classes + c

    out_base = batch * plane_size * num_classes
    # For each idx in [0, plane_size), write num_classes values
    # out[out_base + idx * num_classes + c] = 1 if c == argmax_class[idx] else 0

    # argmax_class has shape (plane_size_padded,) = (8192,)
    # We need to write plane_size * num_classes values
    # Let's use a 2D approach: (plane_size, num_classes)
    # But plane_size=784 is not a power of 2. Use the cols mask.

    # out_offset = out_base + cols[:, None] * num_classes + out_cols[None, :]
    # out_mask2d = mask_cols[:, None] & out_mask[None, :]
    # out_val = tl.where(out_cols[None, :] == argmax_class[:, None], 1, 0)

    out_offsets = out_base + cols[:, None] * num_classes + out_cols[None, :]
    out_mask_2d = mask_cols[:, None] & out_mask[None, :]
    out_vals = tl.where(out_cols[None, :] == argmax_class[:, None], 1, 0)
    tl.store(out_ptr + out_offsets, out_vals, mask=out_mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = self.num_classes
        height, width = x.shape[2], x.shape[3]
        out = torch.empty((batch_size, height, width, num_classes), device=x.device, dtype=torch.int64)
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            num_warps=4,
        )
        return out
