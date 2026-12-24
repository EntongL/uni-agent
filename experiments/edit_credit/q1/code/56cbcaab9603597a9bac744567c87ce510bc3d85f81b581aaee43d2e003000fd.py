import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, OUT, N, L):
    """
    X: 2D tensor of shape (M, N), row-major contiguous.
    OUT: 1D tensor of shape (L,) where L = min(M, N).
    out[i] = 1 if x[i, i] == -inf else 0   (i.e. isneginf(x)[i, i])
    One diagonal element per program; full L-way parallelism.
    """
    i = tl.program_id(0)
    if i >= L:
        return
    x = tl.load(X + i * N + i)
    val = (x == float("-inf")).to(tl.int32)
    tl.store(OUT + i, val)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        L = M if M < N else N
        out = torch.empty(L, device=x.device, dtype=torch.int32)
        _isneginf_diag_kernel[(L,)](x, out, N, L)
        return out
