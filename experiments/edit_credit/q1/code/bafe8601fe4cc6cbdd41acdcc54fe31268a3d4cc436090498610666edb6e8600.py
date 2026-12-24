import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_gather_kernel(input, index, output,
                        batch_size, input_size, num_features):
    row = tl.num_programs(0)  # each program handles one row
    # Actually use program id
    row = tl.program_id(0)
    base_in = input + row * input_size
    base_idx = index + row * num_features
    base_out = output + row * num_features
    for f in range(num_features):
        col = tl.load(base_idx + f)
        val = tl.load(base_in + col)
        val = tl.math.tanh(val)
        tl.store(base_out + f, val)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_features, dim):
        super().__init__()
        self.input_size = input_size
        self.num_features = num_features
        self.dim = dim

    def forward(self, input, index):
        batch_size = input.shape[0]
        output = torch.empty((batch_size, self.num_features),
                             device=input.device, dtype=input.dtype)
        _tanh_gather_kernel((batch_size,), input, index, output,
                            batch_size, self.input_size, self.num_features)
        return output
