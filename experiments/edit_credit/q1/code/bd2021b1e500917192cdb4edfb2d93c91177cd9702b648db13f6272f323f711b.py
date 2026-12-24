import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, param_ptr, out_ptr, n_elements,
                           BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < n_elements
    x = tl.load(x_ptr + offset + tl.arange(0, BLOCK), mask=mask)
    p = tl.load(param_ptr + (offset + tl.arange(0, BLOCK)) % tl.num_programs(0) * 0 + (offset + tl.arange(0, BLOCK)), mask=mask)
    # param is 1-D of size in_features; x is (batch, in_features)
    # We need param indexed by column index within in_features
    # Simpler: pass in_features and compute column index
    result = tl.where(x > 0, x, 0.01 * x)
    tl.store(out_ptr + offset + tl.arange(0, BLOCK), result, mask=mask)


@triton.jit
def _leaky_relu_add_kernel2(x_ptr, param_ptr, out_ptr, in_features,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < in_features
    # load full column tile of param
    p = tl.load(param_ptr + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < in_features, other=0.0)
    # x is (batch, in_features); we process one row's worth per program?
    # Actually let's do a 2D approach: grid over batch, each program handles one row
    row = pid
    cols = tl.arange(0, BLOCK)
    col_mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=col_mask, other=0.0)
    p_val = tl.load(param_ptr + cols, mask=col_mask, other=0.0)
    result = tl.where(x > 0, x, 0.01 * x) + p_val
    tl.store(out_ptr + row * in_features + cols, result, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (x.shape[0],)
        _leaky_relu_add_kernel2[(grid,)](x, self.parameter, out, self.in_features,
                                          BLOCK=self.in_features)
        return out
