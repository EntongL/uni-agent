import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr, NUM_CLASSES, H, W, TOTAL):
    """
    x: [batch, num_classes, H, W] (input)
    out: [batch, H, W, num_classes] (one-hot output)
    Single grid dimension, each program handles one (batch, spatial) pair.
    """
    pid = tl.program_id(0)
    batch = pid // (H * W)
    spatial = pid % (H * W)
    h = spatial // W
    w = spatial % W

    cls = tl.arange(0, 16)
    cls_mask = cls < NUM_CLASSES

    # Load raw x values: x[b, c, h, w]
    x_vals = tl.load(
        x_ptr + batch * NUM_CLASSES * H * W + cls * H * W + h * W + w,
        mask=cls_mask,
        other=float('-inf'),
    )

    # Argmax (tanh is monotonic)
    max_val = tl.max(x_vals)
    is_max = (x_vals == max_val) & cls_mask
    cls_idx = cls * is_max.to(x_vals.dtype)
    argmax_idx = tl.min(cls_idx).to(tl.int32)

    # One-hot store: out[b, h, w, c]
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
        total = batch_size * hw
        out = torch.empty((batch_size, height, width, num_classes), device=x.device, dtype=x.dtype)
        grid = (total,)
        _tanh_one_hot_kernel[grid](x, out, num_classes, height, width, total)
        return out
