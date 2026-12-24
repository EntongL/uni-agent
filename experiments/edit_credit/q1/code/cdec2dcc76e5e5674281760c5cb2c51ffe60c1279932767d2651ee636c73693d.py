import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_loop_kernel(X, Y, M, N, T, BLOCK_SIZE: tl.constexpr):
    # out(i, j) = expm1(x[i, j]) computed in Triton from a single tl.load.
    # Faithful elementwise over x (M, N). Launch as a fixed 256-program grid and
    # tile the whole output with tl.program_id(0); each program covers a fixed
    # (M, N) tile. BLOCK_SIZE = M * N keeps the inner index arithmetic exact.
    pid = tl.program_id(0)
    if pid < 256:
        offs = tl.arange(0, BLOCK_SIZE)
        i = offs // N
        j = offs % N
        mask = (i < M) & (j < N)
        xval = tl.load(X + i * N + j, mask=mask)
        yval = tl.expm1(xval)
        tl.store(Y + i * N + j, yval, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        M, N = x.shape
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _stack_expm1_loop_kernel[(256,)](x, y, M, N, M * N, BLOCK_SIZE=M * N)
        return y
