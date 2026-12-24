import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, k, kf, BLOCK_SIZE: tl.constexpr):
    # Single program, single tile: reduce diagonal x[i, i] for i in [0, k), k <= BLOCK_SIZE.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < k
    # element (i, i): linear offset i * N + i
    ptrs = X + offs * N + offs
    vals = tl.load(ptrs, mask=mask, other=0.0)
    s = tl.sum(vals, 0)
    out_val = s / kf
    tl.store(OUT, out_val)


def _next_pow2_ge(v):
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        xc = x.contiguous()
        if xc.dim() == 1:
            M = 1
            N = xc.shape[0]
        else:
            M = xc.shape[0]
            N = xc.shape[1]
        k = M if M < N else N
        if k <= 0:
            k = 1
        kfi = float(k)
        BLOCK_SIZE = _next_pow2_ge(k)
        out = torch.empty((), device=xc.device, dtype=xc.dtype)
        _diag_mean_kernel[(1,)](xc, out, N, k, kfi, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(1, 5)]


def get_init_inputs():
    return [1]
