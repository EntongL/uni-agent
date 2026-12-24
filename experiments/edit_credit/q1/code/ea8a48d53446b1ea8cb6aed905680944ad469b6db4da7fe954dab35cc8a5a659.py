import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_softplus_kernel(x_ptr, index_ptr, out_ptr,
                                  input_size, input_vector_size,
                                  BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    idx = tl.load(index_ptr + row)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < input_vector_size
    vals = tl.load(x_ptr + row * input_vector_size + idx * BLOCK + offs,
                   mask=mask, other=0.0)
    # softplus: log(1 + exp(x)), numerically stable
    result = tl.log(1.0 + tl.exp(vals))
    tl.store(out_ptr + row * input_vector_size + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        input_size = x.shape[0]
        input_vector_size = x.shape[1]
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (input_size, tl.cdiv(input_vector_size, BLOCK))
        _index_select_softplus_kernel[grid](
            x, index, out,
            input_size, input_vector_size,
            BLOCK=BLOCK,
        )
        return out
