import torch
import triton
import triton.language as tl


@triton.jit
def meshgrid_flip_kernel(x_ptr, y_ptr, out_x_ptr, out_y_ptr,
                         N, M):
    # Each program handles one row i
    i = tl.program_id(0)
    j_offsets = tl.arange(0, M)
    # flipped_x[i, j] = x[N-1-i]
    x_val = tl.load(x_ptr + (N - 1 - i))
    row_out_x = out_x_ptr + i * M + j_offsets
    tl.store(row_out_x, x_val + tl.zeros((M,), dtype=x_ptr.dtype.element_ty))
    # flipped_y[i, j] = y[M-1-j]
    y_val = tl.load(y_ptr + (M - 1 - (j_offsets)))
    tl.store(out_y_ptr + i * M + j_offsets, y_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N = x.shape[0]
        M = y.shape[0]
        out_x = torch.empty((N, M), dtype=x.dtype, device=x.device)
        out_y = torch.empty((N, M), dtype=y.dtype, device=y.device)
        meshgrid_flip_kernel[(N,)](x, y, out_x, out_y, N, M)
        return out_x, out_y
