import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_relu6_kernel(x_ptr, indices_ptr, out_ptr,
                          input_size, num_classes,
                          BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    idx = col * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < num_classes
    col_idx = tl.load(indices_ptr + row * num_classes + idx, mask=mask, other=0)
    vals = tl.load(x_ptr + row * input_size + col_idx, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, 0.0), 6.0)
    tl.store(out_ptr + row * num_classes + idx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, indices_size):
        super().__init__()
        self.input_size = input_size
        self.num_classes = indices_size

    def forward(self, x, indices):
        out = torch.empty_like(indices.to(x.dtype))
        batch_size = x.shape[0]
        num_classes = indices.shape[1]
        BLOCK_N = 32
        grid = (batch_size, (num_classes + BLOCK_N - 1) // BLOCK_N)
        _gather_relu6_kernel[grid](
            x, indices, out,
            self.input_size, num_classes,
            BLOCK_N=BLOCK_N,
        )
        return out
