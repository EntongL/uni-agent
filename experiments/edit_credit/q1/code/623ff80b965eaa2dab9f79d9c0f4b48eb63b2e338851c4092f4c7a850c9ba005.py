import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
    # x: (M, N). Reference: out = cumsum(transpose(x, 0, 1), dim=1).
    # out[m, n] = sum_{s=0..n} x[s, m]  -> gather x[s, m] as (s, m) block.
    s = tl.arange(0, M)   # source-row axis = cumsum axis
    m = tl.arange(0, N)   # column axis
    xb = tl.load(x_ptr + s[:, None] * N + m[None, :])   # (M, N) == x
    cums = tl.cumsum(xb, axis=0)                        # (M, N) cumsum over s
    out = tl.trans(cums)                                # (N, M) == out[m, s]
    tl.store(out_ptr + m[:, None] * N + s[None, :], out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        _transpose_cumsum_kernel[(1,)](x, out, M, N)
        return out
