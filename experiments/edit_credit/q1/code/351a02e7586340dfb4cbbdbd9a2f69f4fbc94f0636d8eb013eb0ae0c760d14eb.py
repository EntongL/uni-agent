import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    x_ptr, out_ptr, num_cols, clamp_val,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=-float('inf'))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    x = x - tl.max(x, axis=0)
    exp_x = tl.exp(x)
    result = exp_x / tl.sum(exp_x, axis=0)
    tl.store(out_ptr + row * num_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if self.softmax_dim == 1:
            num_cols = x.shape[1]
            num_rows = x.shape[0]
            BLOCK = triton.next_power_of_2(num_cols)
            grid = (num_rows,)
        else:
            num_cols = x.shape[0]
            num_rows = x.shape[1]
            BLOCK = triton.next_power_of_2(num_cols)
            grid = (num_rows,)
            x = x.t().contiguous()
            out = out.t()
        _clamp_softmax_kernel[grid](x, out, num_cols, self.clamp_val, BLOCK=BLOCK)
        return out
