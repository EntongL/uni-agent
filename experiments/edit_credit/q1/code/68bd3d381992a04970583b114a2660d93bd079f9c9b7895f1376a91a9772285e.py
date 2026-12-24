import torch
import triton
import triton.language as tl


@triton.jit
def _triu_t_kernel(x_ptr, out_ptr, M, N):
    # out[i, j] = x[j, i] if i >= j else 0
    # x has shape (M, N), out has shape (N, M)
    row = tl.program_id(0)  # index i in out (0..N-1)
    col = tl.program_id(1)  # index j in out (0..M-1)
    val = 0
    if row >= col:
        val = tl.load(x_ptr + col * N + row)  # x[col, row] where x shape (M,N)
    tl.store(out_ptr + row * M + col, val)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, N = x.shape  # x shape (M, N), here M=in row dim, N=col dim
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        _triu_t_kernel[(N, M)](x, out, M, N)
        return out
