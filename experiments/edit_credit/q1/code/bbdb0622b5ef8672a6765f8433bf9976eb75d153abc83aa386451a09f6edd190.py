import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                                   x_len, y_len):
    pid = tl.program_id(0)
    # pid maps to output row index in [0, x_len * y_len)
    # output layout: for i in range(x_len), for j in range(y_len):
    #   row = i * y_len + j
    #   out[2*row + 0] = sigmoid(x[i])
    #   out[2*row + 1] = sigmoid(y[j])
    i = pid // y_len
    j = pid % y_len
    xv = tl.load(x_ptr + i)
    yv = tl.load(y_ptr + j)
    sx = tl.sigmoid(xv)
    sy = tl.sigmoid(yv)
    tl.store(out_ptr + 2 * pid + 0, sx)
    tl.store(out_ptr + 2 * pid + 1, sy)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        x_len = x.size(0)
        y_len = y.size(0)
        out = torch.empty((x_len * y_len, 2), device=x.device, dtype=x.dtype)
        grid = (x_len * y_len,)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, x_len, y_len)
        return out
