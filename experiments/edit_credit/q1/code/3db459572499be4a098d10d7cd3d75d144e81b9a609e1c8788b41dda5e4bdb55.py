import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr, M, N):
    pid = tl.program_id(0)
    # each program handles one row i of the M x N output grid
    i = pid
    # load x[i] and the full y vector
    xi = tl.load(x_ptr + i)
    y_vals = tl.load(y_ptr + tl.arange(0, N))
    # z1 = x[i] (broadcast over j), z2 = y[j]
    # output row: [sigmoid(x[i]), sigmoid(y[0]), sigmoid(x[i]), sigmoid(y[1]), ...]
    # actually stack((z1, z2), 2) gives shape (M, N, 2), view(-1, 2)
    # so output[2*j] = sigmoid(z1[i,j]) = sigmoid(x[i])
    #    output[2*j+1] = sigmoid(z2[i,j]) = sigmoid(y[j])
    sx = tl.sigmoid(xi)
    sy = tl.sigmoid(y_vals)
    # write interleaved: for each j, out[2*j] = sx, out[2*j+1] = sy[j]
    j = tl.arange(0, N)
    tl.store(out_ptr + 2 * j, sx)
    tl.store(out_ptr + 2 * j + 1, sy)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        M = x.size(0)
        N = y.size(0)
        out = torch.empty(2 * N * M, device=x.device, dtype=x.dtype)
        grid = (M,)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, M, N, num_warps=1)
        return out.view(-1, 2)
