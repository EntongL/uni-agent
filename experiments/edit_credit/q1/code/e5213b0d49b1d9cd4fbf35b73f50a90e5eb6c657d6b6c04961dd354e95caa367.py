import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(x_ptr, out_ptr, input_dim1, input_dim2,
                                total_flattened, out_width,
                                BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # left slice: [0, input_dim1)
    left_off = tl.arange(0, BLOCK)
    left_mask = left_off < input_dim1
    left_vals = tl.load(x_ptr + row * total_flattened + left_off,
                        mask=left_mask, other=0)
    # right slice: [input_dim1, input_dim2)
    right_off = input_dim1 + tl.arange(0, BLOCK)
    right_mask = right_off < input_dim2
    right_vals = tl.load(x_ptr + row * total_flattened + right_off,
                         mask=right_mask, other=0)
    result = (left_vals != 0) | (right_vals != 0)
    out_off = tl.arange(0, BLOCK)
    out_mask = out_off < out_width
    tl.store(out_ptr + row * out_width + out_off,
             result.to(tl.float32), mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2
        self.flattened_size = flattened_size

    def forward(self, x):
        x_flat = x.reshape(x.shape[0], -1)
        total_flattened = x_flat.shape[1]
        out_width = self.input_dim2 - self.input_dim1
        out = torch.empty((x_flat.shape[0], out_width),
                          device=x.device, dtype=torch.float32)
        BLOCK = 16
        grid = (x_flat.shape[0],)
        _flatten_logical_or_kernel[grid](
            x_flat, out, self.input_dim1, self.input_dim2,
            total_flattened, out_width,
            BLOCK=BLOCK,
        )
        return out
