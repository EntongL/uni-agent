import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr, NUM_CLASSES, H, W):
    """
    x: [batch, num_classes, H, W] contiguous float32
    out: [batch, H, W, num_classes] contiguous int64

    out[b,h,w,c] = 1 if c == argmax_c(tanh(x[b,c,h,w])) else 0
    """
    batch = tl.program_id(0)
    spatial = tl.program_id(1)
    h = spatial // W
    w = spatial % W

    # Process one class at a time to find argmax
    # First pass: find the max value and its index
    best_val = float('-inf')
    best_idx = 0
    for c in range(0, NUM_CLASSES):
        val = tl.load(x_ptr + batch * NUM_CLASSES * H * W + c * H * W + h * W + w)
        tval = tl.math.tanh(val)
        if tval > best_val:
            best_val = tval
            best_idx = c

    # Write one-hot
    for c in range(0, NUM_CLASSES):
        val = 1 if c == best_idx else 0
        tl.store(
            out_ptr + batch * H * W * NUM_CLASSES + spatial * NUM_CLASSES + c,
            val,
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
        # F.one_hot returns int64 by default
        out = torch.zeros((batch_size, height, width, num_classes), device=x.device, dtype=torch.int64)
        grid = (batch_size, hw)
        _tanh_one_hot_kernel[grid](x, out, num_classes, height, width)
        return out
