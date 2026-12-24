import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, Out, R, C, K, BLOCK_SIZE: tl.constexpr):
    # X is 2D (R, C) row-major contiguous. Diagonal element i is X[i, i], i in [0, K), K=min(R,C).
    # Linear (row-major) offset of X[i, i] = i*C + i = i*(C+1).
    # Single program loops over the 1-D diagonal in tiles and accumulates a running sum.
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for start in tl.range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        ptrs = X + offs * (C + 1)
        vals = tl.load(ptrs, mask=mask, other=0.0)
        acc += tl.sum(vals)
    tl.store(Out, acc / K)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        # K = diagonal length = the smaller of R and C, computed without min()/max() builtins.
        K = R if R < C else C
        out = torch.empty((), device=x.device, dtype=x.dtype)
        # Fixed power-of-two tile; the tl.range loop + mask cover any K (including K < BLOCK_SIZE).
        BLOCK_SIZE = 128
        _diag_mean_kernel[(1,)](x, out, R, C, K, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(1, 5)]


def get_init_inputs():
    return [1]
