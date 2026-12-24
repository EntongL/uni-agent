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
        val = tl.load(X_ptr + idx * stride_diag, mask=mask)
        acc += val
    s = tl.sum(acc)
    m = s / D
    tl.store(OUT_ptr, m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x2 = x
        if x2.dim() == 1:
            # torch.diag on 1D builds a 2D matrix; but reference uses 2D path.
            # Fallback handled below only for 2D; guard for safety.
            raise NotImplementedError("expected 2D input")
        R = x2.shape[0]
        C = x2.shape[1]
        D = min(R, C)
        stride0 = x2.stride(0)
        stride1 = x2.stride(1)
        stride_diag = stride0 + stride1
        out = torch.empty((), device=x2.device, dtype=x2.dtype)
        BLOCK_SIZE = 32
        _diag_mean_kernel[(1,)](x2, out, D, stride_diag, BLOCK_SIZE=BLOCK_SIZE)
        return out
