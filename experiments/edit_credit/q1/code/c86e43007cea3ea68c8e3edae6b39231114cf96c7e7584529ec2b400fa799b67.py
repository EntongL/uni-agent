import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(x_ptr, out_ptr, dim_size, height, width, threshold):
    # x shape: (batch, dim_size, height, width)
    # For each (h, w) column, compute across dim_size:
    #   all(x > threshold, dim=0) -> bool per (h,w)
    #   argmax of that bool vector over dim 0 -> index in [0, dim_size)
    # But argmax_dim=0 means reduce over dim 0 (batch). Result shape: (height, width)
    # all over dim 0 gives a scalar bool per (h,w). argmax of a scalar over dim 0 is 0.
    # Actually: x is (16, 3, 256, 256). all(dim=0) -> (3, 256, 256) bool.
    # argmax(dim=0) on (3, 256, 256) -> (256, 256) int, index in [0,3).
    h = tl.program_id(0)
    w = tl.program_id(1)
    # load the column: dim_size values at (d, h, w) for d in [0, dim_size)
    # x[d, h, w] = x_ptr[d * height * width + h * width + w]
    d = tl.arange(0, dim_size)
    vals = tl.load(x_ptr + d * height * width + h * width + w)
    mask = vals > threshold  # bool per d
    # argmax of mask (as float) over d: first index where mask is True, else 0
    # torch.argmax returns first occurrence of max. For bool, max is 1 if any True.
    # If any True, argmax = first d where True. If all False, argmax = 0.
    mask_f = mask.to(tl.float32)
    max_val = tl.max(mask_f, axis=0)
    if max_val > 0:
        # first index where mask is True
        # use cumulative: find smallest d where mask_f == 1
        # trick: where mask, d, large; then min
        idx = tl.where(mask_f > 0, d, dim_size)
        result = tl.min(idx, axis=0)
    else:
        result = tl.zeros((), dtype=tl.int32)
    tl.store(out_ptr + h * width + w, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        # x: (batch, input_dim, height, width)
        # all(x > threshold, dim=0) -> (input_dim, height, width) bool
        # argmax(..., dim=0) -> (height, width)
        batch, dim_size, height, width = x.shape
        out = torch.empty((height, width), device=x.device, dtype=torch.int64)
        grid = (height, width)
        _all_argmax_kernel[grid](x, out, dim_size, height, width, self.threshold_value)
        return out
