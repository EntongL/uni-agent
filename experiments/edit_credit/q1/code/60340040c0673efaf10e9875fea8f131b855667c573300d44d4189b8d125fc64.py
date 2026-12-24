import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr, in_size, out_size):
    # Each program handles one output row (i, j) pair flattened.
    # Output is (in_size * out_size, 2)
    # For row index n: i = n // out_size, j = n % out_size
    # out[n, 0] = sigmoid(x[i])
    # out[n, 1] = sigmoid(y[j])
    n = tl.program_id(0)
    i = n // out_size
    j = n % out_size
    x_val = tl.load(x_ptr + i)
    y_val = tl.load(y_ptr + j)
    x_sig = tl.sigmoid(x_val)
    y_sig = tl.sigmoid(y_val)
    tl.store(out_ptr + n * 2 + 0, x_sig)
    tl.store(out_ptr + n * 2 + 1, y_sig)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        in_size = x.size(0)
        out_size = y.size(0)
        result = torch.empty((in_size * out_size, 2), device=x.device, dtype=x.dtype)
        grid = (in_size * out_size,)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, result, in_size, out_size)
        return result
