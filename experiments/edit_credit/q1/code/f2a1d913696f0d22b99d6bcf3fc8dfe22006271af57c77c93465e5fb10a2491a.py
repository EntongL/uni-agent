import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Y, M, N, BLK: tl.constexpr):
    # Each program handles one main-diagonal element i (i in [0, M) where M=min(M,N)).
    # out[i] = isneginf(x[i, i]) == (x[i, i] == -inf)
    i = tl.program_id(0)
    off = i * N + i
    v = tl.load(X + off)
    isneg = (v == float("-inf")).to(Y.dtype.element_ty)
    tl.store(Y + i, isneg)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape=None):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        D = min(M, N)
        y = torch.empty((D,), device=x.device, dtype=torch.bool)
        if D > 0:
            _isneginf_diag_kernel[(D,)](x, y, M, N, BLK=1)
        return y
