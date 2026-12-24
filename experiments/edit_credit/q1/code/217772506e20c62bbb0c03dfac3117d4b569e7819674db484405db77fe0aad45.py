import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr, HW, NUM_CLASSES, H, W):
    """
    x: [batch, num_classes, H, W] (input)
    out: [batch, H, W, num_classes] (one-hot output)

    For each batch element and each spatial position (h,w):
      1. Apply tanh to x[batch, :, h, w]  (over num_classes)
      2. Find argmax over the class dimension
      3. Write one-hot vector to out[batch, h, w, :]
    """
    batch = tl.program_id(0)
    spatial = tl.program_id(1)
    # Each program handles one spatial position
    # spatial index goes from 0 to H*W-1
    h = spatial // W
    w = spatial % W

    # Load the class vector for this spatial position: [NUM_CLASSES]
    # x[batch, c, h, w] is at offset: batch * NUM_CLASSES * H * W + c * H * W + h * W + w
    cls = tl.arange(0, 16)
    cls_mask = cls < NUM_CLASSES

    x_vals = tl.load(
        x_ptr + batch * NUM_CLASSES * H * W + cls * H * W + h * W + w,
        mask=cls_mask,
        other=0.0,
    )
    # Apply tanh
    x_vals = tl.math.tanh(x_vals)
    # Argmax over classes
    max_val = tl.max(x_vals)
    is_max = (x_vals == max_val) & cls_mask
    cls_idx = cls * is_max.to(x_vals.dtype)
    argmax_idx = tl.min(cls_idx).to(tl.int32)

    # Write one-hot: out[batch, h, w, c] = 1 if c == argmax_idx else 0
    # out offset: batch * H * W * NUM_CLASSES + (h * W + w) * NUM_CLASSES + c
    one_hot = (cls == argmax_idx).to(tl.float32)
    tl.store(
        out_ptr + batch * H * W * NUM_CLASSES + spatial * NUM_CLASSES + cls,
        one_hot,
        mask=cls_mask,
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
        out = torch.empty((batch_size, height, width, num_classes), device=x.device, dtype=x.dtype)
        grid = (batch_size, hw)
        _tanh_one_hot_kernel[grid](x, out, hw, num_classes, height, width)
        return out
