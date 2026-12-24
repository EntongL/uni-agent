import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(x_ptr, out_ptr, DIM_SIZE: tl.constexpr, height, width, threshold):
    h = tl.program_id(0)
    w = tl.program_id(1)
    d = tl.arange(0, DIM_SIZE)
    vals = tl.load(x_ptr + d * height * width + h * width + w)
    mask_f = (vals > threshold).to(tl.float32)
    max_val = tl.max(mask_f, axis=0)
    if max_val > 0:
        idx = tl.where(mask_f > 0, d, DIM_SIZE)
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
        batch, dim_size, height, width = x.shape
        out = torch.empty((height, width), device=x.device, dtype=torch.int64)
        grid = (height, width)
        _all_argmax_kernel[grid](x, out, dim_size, height, width, self.threshold_value)
        return out
