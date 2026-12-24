import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (after dropping the pure no-op nn.Identity wrapper, which is
# value-identical to its argument): out = torch.cumsum(x, dim=0) for a 2D (M, N)
# tensor, i.e. out[i, j] = sum_{t=0..i} x[t, j]  (independent prefix chain per column).
#
# Each Triton program owns one output column and walks the M-row accumulation axis
# with a running carry; columns are independent -> one program per column gives N
# parallel programs, each holding the strictly serial per-column prefix dependency.
@triton.jit
def _cumsum_dim0_kernel(
    x_ptr,
    out_ptr,
    M,                 # rows == accumulation-axis length
    row_stride,        # == N, element distance between consecutive rows
):
    pid_c = tl.program_id(0)          # column index (one program per column)
    xp = x_ptr + pid_c
    op = out_ptr + pid_c

    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for i in range(M):
        v = tl.load(xp + i * row_stride)
        acc += v
        tl.store(op + i * row_stride, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        grid = (N,)                       # one program per column
        _cumsum_dim0_kernel[grid](x, out, M, N)
        return out                        # nn.Identity(x) == x; return scan result directly


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
