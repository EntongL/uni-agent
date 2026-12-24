import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr, NUM_CLASSES, H, W):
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
    h = spatial // W
    w = spatial % W

    # Load the class vector for this spatial position
    # x[batch, c, h, w] offset: batch * NUM_CLASSES * H * W + c * H * W + h * W + w
    cls = tl.arange(0, 16)
    cls_mask = cls < NUM_CLASSES

    # Use -inf so masked classes never win argmax
    x_vals = tl.load(
        x_ptr + batch * NUM_CLASSES * H * W + cls * H * W + h * W + w,
        mask=cls_mask,
        other=float('-inf'),
    )
    # tanh is monotonically increasing, so argmax(tanh(x)) == argmax(x)
    # But we still apply tanh for correctness of the computation
    x_vals = tl.math.tanh(x_vals)
    # Argmax over classes
    max_val = tl.max(x_vals)
    is_max = (x_vals == max_val) & cls_mask
    cls_idx = cls * is_max.to(x_vals.dtype)
    argmax_idx = tl.min(cls_idx).to(tl.int32)

    # Write one-hot: out[batch, h, w, c]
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
        _tanh_one_hot_kernel[grid](x, out, num_classes, height, width)
        return out
