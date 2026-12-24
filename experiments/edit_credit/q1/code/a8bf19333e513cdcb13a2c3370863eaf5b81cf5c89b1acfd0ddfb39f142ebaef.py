import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_softplus_kernel(x_ptr, index_ptr, out_ptr,
                                  input_vector_size, index_size,
                                  BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < index_size
    idx = tl.load(index_ptr + offs, mask=mask, other=0)
    vals = tl.load(x_ptr + row * input_vector_size + idx, mask=mask, other=0.0)
    result = tl.log(1.0 + tl.exp(vals))
    tl.store(out_ptr + row * index_size + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        input_size = x.shape[0]
        input_vector_size = x.shape[1]
        index_size = index.shape[0]
        out = torch.empty((input_size, index_size), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (input_size, (index_size + BLOCK - 1) // BLOCK)
        _index_select_softplus_kernel[grid](
            x, index, out,
            input_vector_size, index_size,
            BLOCK=BLOCK,
        )
        return out
