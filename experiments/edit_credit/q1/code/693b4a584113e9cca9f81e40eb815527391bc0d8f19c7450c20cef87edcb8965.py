import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(x_ptr, out_ptr, input_dim1, input_dim2,
                                batch_size, numel_row, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    # columns of interest are 0 .. input_dim2
    cols = tl.arange(0, BLOCK)
    mask = cols < input_dim2
    left = tl.load(x_ptr + row * numel_row + cols, mask=(cols < input_dim1) & mask, other=0.0)
    right = tl.load(x_ptr + row * numel_row + input_dim1 + cols, mask=(cols < (input_dim2 - input_dim1)) & mask, other=0.0)
    result = tl.logical_or(left != 0, right != 0).to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + row * input_dim2 + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        numel_row = x[0].numel()
        out = torch.empty((batch_size, self.input_dim2), device=x.device, dtype=x.dtype)
        BLOCK = 16
        _flatten_logical_or_kernel[(batch_size,)](
            x, out, self.input_dim1, self.input_dim2,
            batch_size, numel_row, BLOCK=BLOCK,
        )
        return out
