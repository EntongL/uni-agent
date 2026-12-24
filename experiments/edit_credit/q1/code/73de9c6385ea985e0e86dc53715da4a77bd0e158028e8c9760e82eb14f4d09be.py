import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_erf_kernel(
    x_ptr, indices_ptr, out_ptr,
    batch_size, sequence_length, input_size, index_length,
    erf_scaling_factor,
):
    # out shape: [batch_size, index_length, input_size]
    # x shape:   [batch_size, sequence_length, input_size]
    # select on dim=1 (sequence_length) using indices
    row = tl.program_id(0)
    b = row // (index_length * input_size)
    rem = row % (index_length * input_size)
    i = rem // input_size
    col = rem % input_size
    idx = tl.load(indices_ptr + i)
    val = tl.load(x_ptr + (b * sequence_length + idx) * input_size + col)
    result = tl.erf(val * erf_scaling_factor)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_length, erf_scaling_factor):
        super().__init__()
        self.erf_scaling_factor = erf_scaling_factor

    def forward(self, x, indices):
        batch_size, sequence_length, input_size = x.shape
        index_length = indices.shape[0]
        out = torch.empty((batch_size, index_length, input_size),
                          device=x.device, dtype=x.dtype)
        grid = (batch_size * index_length * input_size,)
        _index_select_erf_kernel[grid](
            x, indices, out,
            batch_size, sequence_length, input_size, index_length,
            self.erf_scaling_factor,
        )
        return out
