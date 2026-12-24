import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Y, M, N, D, BLK: tl.constexpr):
    # One program per main-diagonal element i in [0, D). D = shorter side, so
    # both i and (i, i) are in-bounds. out[i] = isneginf(x[i, i]) == (x[i, i] == -inf)
    i = tl.program_id(0)
    v = tl.load(X + i * N + i)
    isneg = (v == float("-inf")).to(Y.dtype.element_ty)
    tl.store(Y + i, isneg)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape=None):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        m = x.shape[0]
        n = x.shape[1]
        # diagonal length == shorter side, mirroring torch.diag
        if m <= n:
            d = m
        else:
            d = n
        y = torch.empty((d,), device=x.device, dtype=torch.bool)
        if d > 0:
            _isneginf_diag_kernel[(d,)](x, y, m, n, d, BLK=1)
        return y
