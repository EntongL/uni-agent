import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, k, BLOCK_SIZE: tl.constexpr):
    # Single program reduces the diagonal x[i, i] for i in [0, k) of a 2D row-major (M, N) tensor.
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_SIZE)
    idx0 = tl.int32(0)
    while idx0 < k:
        cur = idx0 + offs
        mask = cur < k
        # element (cur, cur): linear offset cur * N + cur
        ptrs = X + cur * N + cur
        vals = tl.load(ptrs, mask=mask, other=0.0)
        acc += vals
        idx0 += BLOCK_SIZE
    s = tl.sum(acc, 0)
    out_val = s / tl.cast(k, s.dtype)
    tl.store(OUT, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        xc = x.contiguous()
        if xc.dim() == 1:
            # degenerate: treat as (1, N) diagonal of length 1 -> x[0]
            M = 1
            N = xc.shape[0]
        else:
            M = xc.shape[0]
            N = xc.shape[1]
        k = M if M < N else N
        if k <= 0:
            k = 1
        # keep computation dtype == reference (input dtype for mean of diag)
        out = torch.empty((), device=xc.device, dtype=xc.dtype)
        BLOCK_SIZE = 32
        _diag_mean_kernel[(1,)](xc, out, N, k, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(1, 5)]


def get_init_inputs():
    return [1]
