import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(x_ptr, out_ptr, input_dim1, input_dim2,
                                batch_size, flattened_size,
                                BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    # x is (batch, channels, height, width); flattened per row is flattened_size
    # We need out[row, i] = logical_or(x_flat[row, i], x_flat[row, i + input_dim1])
    # for i in range(input_dim2 - input_dim1)
    result_size = input_dim2 - input_dim1
    x_row = x_ptr + row * flattened_size
    out_row = out_ptr + row * result_size
    for off in range(0, result_size, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < result_size
        a = tl.load(x_row + cols, mask=mask, other=0.0)
        b = tl.load(x_row + input_dim1 + cols, mask=mask, other=0.0)
        result = tl.logical_or(a != 0, b != 0).to(tl.float32)
        tl.store(out_row + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2
        self.flattened_size = flattened_size

    def forward(self, x):
        batch_size = x.shape[0]
        result_size = self.input_dim2 - self.input_dim1
        out = torch.empty((batch_size, result_size), device=x.device, dtype=torch.float32)
        BLOCK = 32
        grid = (batch_size,)
        _flatten_logical_or_kernel[grid](
            x, out, self.input_dim1, self.input_dim2,
            batch_size, self.flattened_size,
            BLOCK=BLOCK,
        )
        return out
