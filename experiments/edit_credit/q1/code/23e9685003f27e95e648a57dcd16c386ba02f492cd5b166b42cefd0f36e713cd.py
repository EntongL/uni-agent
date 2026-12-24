import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, indices_ptr, param_ptr, out_ptr,
                        input_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # gather index for this row
    idx = tl.load(indices_ptr + row)
    # load the gathered value: x[row, idx]
    val = tl.load(x_ptr + row * input_size + idx)
    # load param element-wise: param is (1, input_size), we need param[0, idx]
    pval = tl.load(param_ptr + idx)
    tl.store(out_ptr + row * input_size + idx, val * pval)


@triton.jit
def _gather_mul_full_kernel(x_ptr, indices_ptr, param_ptr, out_ptr,
                            batch_size, input_size, BLOCK: tl.constexpr):
    # Each program handles one row, writes full output row
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    val = tl.load(x_ptr + row * input_size + idx)
    # load full param row
    cols = tl.arange(0, BLOCK)
    pvals = tl.load(param_ptr + cols)
    # result: gather_result * param, where gather_result is (batch, 1) broadcast
    # Actually gather_result has shape (batch_size, 1), param has shape (1, input_size)
    # result = gather_result * param -> (batch_size, input_size)
    # So result[row, col] = x[row, idx] * param[0, col]
    result = val * pvals
    tl.store(out_ptr + row * input_size + cols, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        batch_size = x.shape[0]
        input_size = x.shape[1]
        result = torch.empty((batch_size, input_size), device=x.device, dtype=x.dtype)
        _gather_mul_full_kernel[(batch_size,)](
            x, indices, self.param_dict["param_0"], result,
            batch_size, input_size,
            BLOCK=input_size,
        )
        return result
