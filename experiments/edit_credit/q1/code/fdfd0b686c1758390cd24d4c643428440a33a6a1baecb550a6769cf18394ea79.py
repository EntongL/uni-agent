import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softmax_diag_kernel(x, out, N):
    # Each program handles one row i, computes softmax over the row,
    # and stores the diagonal element (row i, col i).
    row_start = x + tl.program_id(0) * N
    # Load the entire row
    cols = tl.arange(0, N)
    x_row = tl.load(row_start + cols)
    x_max = tl.max(x_row)
    exp_x = tl.exp(x_row - x_max)
    denom = tl.sum(exp_x)
    i = tl.program_id(0)
    # Diagonal element is at col i
    diag_exp_val = tl.sum(tl.where(cols == i, exp_x, 0))
    diag_softmax = diag_exp_val / denom
    tl.store(out + i, diag_softmax)


class ModelNew(nn.Module):
    def __init__(self, input_size, diag_size):
        super().__init__()
        self.input_size = input_size
        self.diag_size = diag_size
        self.N = 2 * input_size

    def forward(self, x):
        N = self.N
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        softmax_diag_kernel[(N,)](x, out, N)
        return out
