import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x, indices, param, out, batch_size, input_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    # gather index for this row
    idx = tl.load(indices + row)
    # load the gathered value: x[row, idx]
    val = tl.load(x + row * input_size + idx)
    # load param elements for this block: param[0, col_block*BLOCK : (col_block+1)*BLOCK]
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    pvals = tl.load(param + cols)
    # result: val * pvals, store to out[row, cols]
    tl.store(out + row * input_size + cols, val * pvals)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        batch_size = x.shape[0]
        input_size = self.input_size
        param_to_use = self.param_dict["param_0"]
        out = torch.empty((batch_size, input_size), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (batch_size, input_size // BLOCK)
        _gather_mul_kernel[grid](x, indices, param_to_use, out, batch_size, input_size, BLOCK=BLOCK)
        return out
