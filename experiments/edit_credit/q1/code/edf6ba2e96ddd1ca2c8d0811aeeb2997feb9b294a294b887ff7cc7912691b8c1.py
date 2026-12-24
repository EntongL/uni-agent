import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_gather_kernel(input, index, output,
                        batch_size, input_size, num_features,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_SIZE
    col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < num_features
    idx = tl.load(index + row * num_features + col_offsets, mask=col_mask)
    vals = tl.load(input + row * input_size + idx, mask=col_mask)
    tl.store(output + row * num_features + col_offsets, tl.math.tanh(vals), mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_features, dim):
        super().__init__()
        self.input_size = input_size
        self.num_features = num_features
        self.dim = dim

    def forward(self, input, index):
        batch_size = input.shape[0]
        num_features = self.num_features
        output = torch.empty((batch_size, num_features), device=input.device, dtype=input.dtype)
        BLOCK_SIZE = 16
        grid = (batch_size, triton.cdiv(num_features, BLOCK_SIZE))
        _tanh_gather_kernel[grid](input, index, output,
                                  batch_size, self.input_size, num_features,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return output
