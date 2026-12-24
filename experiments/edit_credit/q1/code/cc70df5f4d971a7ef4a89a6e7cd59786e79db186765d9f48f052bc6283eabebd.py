import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_erf_kernel(
    x_ptr, indices_ptr, out_ptr,
    batch_size, sequence_length, input_size, index_length,
    erf_scaling_factor,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // sequence_length
    s = row % sequence_length
    base = (b * sequence_length + s) * input_size
    for i in range(0, index_length):
        idx = tl.load(indices_ptr + i)
        val = tl.load(x_ptr + base + idx)
        result = tl.erf(val * erf_scaling_factor)
        tl.store(out_ptr + row * index_length + i, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_length, erf_scaling_factor):
        super().__init__()
        self.erf_scaling_factor = erf_scaling_factor

    def forward(self, x, indices):
        batch_size, sequence_length, input_size = x.shape
        index_length = indices.shape[0]
        out = torch.empty((batch_size, sequence_length, index_length),
                          device=x.device, dtype=x.dtype)
        grid = (batch_size * sequence_length,)
        _index_select_erf_kernel[grid](
            x, indices, out,
            batch_size, sequence_length, input_size, index_length,
            self.erf_scaling_factor,
            BLOCK=1,
        )
        return out
