import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_normalize_kernel(x_ptr, out_ptr, N, diagonal, p, eps, dim):
    # x is N x N, we process the entire matrix in one program
    # Load the full matrix
    rows = tl.arange(0, N)
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + rows * N + cols)

    # Apply triu mask: keep elements where col - row >= diagonal
    mask = (cols - rows) >= diagonal
    x = tl.where(mask, x, 0.0)

    # Normalize along dim=0: compute norm along axis 0
    # norm = (sum(|x|^p, dim=0) + eps)^(1/p)
    # For p=2: norm = sqrt(sum(x^2, dim=0) + eps)
    if p == 2:
        norm_sq = tl.sum(x * x, axis=0) + eps
        norm = tl.sqrt(norm_sq)
        # norm is shape (N,), broadcast to (N, N) along axis 0
        result = x / norm[None, :]
    else:
        # General p-norm
        abs_x = tl.abs(x)
        norm_p = tl.sum(tl.power(abs_x, p), axis=0) + eps
        norm = tl.power(norm_p, 1.0 / p)
        result = x / norm[None, :]

    tl.store(out_ptr + rows * N + cols, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, p, dim, eps):
        super().__init__()
        self.input_size = input_size
        self.p = p
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        _triu_normalize_kernel[(1,)](x, out, N, self.input_size, self.p, self.eps, self.dim)
        return out
