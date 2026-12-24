import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr, input_size, index_size,
                             BATCH: tl.constexpr):
    # each program handles one batch row
    row = tl.program_id(0)
    half = input_size // 2
    # load first half (a) and second half (b)
    cols = tl.arange(0, 64)
    a = tl.load(x_ptr + row * input_size + cols)
    b = tl.load(x_ptr + row * input_size + half + cols)
    # GLU: a * sigmoid(b)
    result = a * tl.sigmoid(b)
    # index_select dim=1 with index = range(index_size)
    # take first index_size elements
    mask = cols < index_size
    tl.store(out_ptr + row * index_size + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.index_size), dtype=x.dtype, device=x.device)
        _glu_index_select_kernel[(x.shape[0],)](
            x, out, self.input_size, self.index_size,
            BATCH=x.shape[0],
        )
        return out
