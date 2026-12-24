import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, indices_ptr, param_ptr, out_ptr,
                        batch_size, input_size,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    if row < batch_size:
        # Load the gathered scalar: x[row, indices[row]]
        idx = tl.load(indices_ptr + row)
        val = tl.load(x_ptr + row * input_size + idx)
        # Load param vector of shape (input_size,)
        cols = tl.arange(0, BLOCK)
        mask = cols < input_size
        pvals = tl.load(param_ptr + cols, mask=mask, other=0.0)
        # result[row, col] = val * param[0, col]
        tl.store(out_ptr + row * input_size + cols, val * pvals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        result = torch.empty_like(x)
        _gather_mul_kernel[(x.shape[0],)](
            x, indices, self.param_dict["param_0"], result,
            x.shape[0], x.shape[1],
            BLOCK=256,
        )
        return result
