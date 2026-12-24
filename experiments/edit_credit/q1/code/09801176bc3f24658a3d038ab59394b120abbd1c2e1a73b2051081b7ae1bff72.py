import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X_ptr, OUT_ptr, D, stride_diag, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X_ptr.dtype.element_ty)
    for start in range(0, D, BLOCK_SIZE):
        idx = start + offs
        mask = idx < D
        val = tl.load(X_ptr + idx * stride_diag, mask=mask, other=0.0)
        acc += val
    s = tl.sum(acc)
    m = s / D
    tl.store(OUT_ptr, m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        D = R if R < C else C
        stride_diag = x.stride(0) + x.stride(1)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 32
        _diag_mean_kernel[(1,)](x, out, D, stride_diag, BLOCK_SIZE=BLOCK_SIZE)
        return out
