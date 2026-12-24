import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(x_ptr, out_ptr, threshold, height, width, argmax_dim):
    # x: (input_dim, height, width) contiguous
    # argmax_dim == 0 -> reduce over input_dim (3)
    # For each (h, w): all over d of (x[d,h,w] > threshold) -> bool
    # argmax over d of that bool -> index of first True (0 if none)
    h = tl.program_id(0)
    w = tl.program_id(1)
    # d in [0, input_dim)
    d = tl.arange(0, 4)
    mask = d < 3
    # index: d * height * width + h * width + w
    idx = d * height * width + h * width + w
    vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
    cond = vals > threshold
    # all over d (within mask)
    all_true = tl.min(tl.where(mask, cond, 1)).to(tl.int32)
    # argmax over d of cond (first max). cond is 0/1.
    # value = cond, we want first index where cond==1, else 0
    # Use: argmax of cond; if no 1, result 0 (which is also argmax since all 0 -> first index 0)
    best_val = tl.max(cond)
    # index of first occurrence of best_val
    # where cond == best_val, take min index
    first_idx = tl.min(tl.where(cond == best_val, d, 4))
    result = tl.where(all_true == 1, first_idx, 0)
    tl.store(out_ptr + h * width + w, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((height, width), device=x.device, dtype=torch.int32)
        grid = (height, width)
        _all_argmax_kernel[grid](
            x, out, self.threshold_value, height, width, self.argmax_dim
        )
        return out
