import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(x_ptr, out_ptr, DIM_SIZE: tl.constexpr, height, width, threshold):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = height * width
    # Each program handles a stripe of rows
    rows_per_prog = tl.cdiv(total, num_progs)
    start = pid * rows_per_prog
    end = tl.minimum(start + rows_per_prog, total)
    for idx in range(start, end):
        h = idx // width
        w = idx % width
        d = tl.arange(0, DIM_SIZE)
        vals = tl.load(x_ptr + d * height * width + h * width + w)
        mask_f = (vals > threshold).to(tl.float32)
        max_val = tl.max(mask_f, axis=0)
        if max_val > 0:
            idx_d = tl.where(mask_f > 0, d, DIM_SIZE)
            result = tl.min(idx_d, axis=0)
        else:
            result = tl.zeros((), dtype=tl.int32)
        tl.store(out_ptr + idx, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch, dim_size, height, width = x.shape
        out = torch.empty((height, width), device=x.device, dtype=torch.int64)
        grid = (256,)
        _all_argmax_kernel[grid](x, out, dim_size, height, width, self.threshold_value)
        return out
