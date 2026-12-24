import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_abs_where_kernel(x_ptr, y_ptr, threshold_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    y = tl.load(y_ptr + offs, mask=mask, other=0)
    threshold = tl.load(threshold_ptr + offs, mask=mask, other=0.0)
    logical = (x != 0) & (y != 0)
    val = tl.abs(logical.to(tl.float32))
    result = tl.where(val > threshold, val, threshold)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, threshold_value):
        super().__init__()
        self.threshold = nn.Parameter(torch.full(tensor_shape, threshold_value))

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _logical_and_abs_where_kernel[grid](
            x, y, self.threshold, out, n_elements, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
