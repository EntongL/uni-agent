import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(
    X, Y, OUT,
    N, M,
    BLOCK_IJ: tl.constexpr,
):
    # Each program handles a tile of (i, j) pairs.
    # Output layout mirrors torch:
    #   z1[i,j] = x[i], z2[i,j] = y[j]
    #   stack((z1,z2), 2) -> (N, M, 2); z[i,j,0]=x[i], z[i,j,1]=y[j]
    #   view(-1, 2) -> row k = i*M + j : [x[i], y[j]]
    i = tl.program_id(0)
    j = tl.program_id(1)

    x_val = tl.load(X + i)
    y_val = tl.load(Y + j)

    out0 = 1.0 / (1.0 + tl.exp(-x_val))
    out1 = 1.0 / (1.0 + tl.exp(-y_val))

    k = i * M + j
    tl.store(OUT + k * 2 + 0, out0)
    tl.store(OUT + k * 2 + 1, out1)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        M = y.numel()
        out = torch.empty((N * M, 2), device=x.device, dtype=x.dtype)

        grid = (N, M)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, N, M, BLOCK_IJ=1)
        return out
