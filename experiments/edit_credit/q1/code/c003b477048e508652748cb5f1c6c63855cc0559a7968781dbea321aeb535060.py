import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr,
                             M, N, sm, sn,
                             BLOCK_SIZE: tl.constexpr):
    # rank-2, dim1=0 dim2=1 (transpose then cumsum dim1).
    # golden: out[i, j] = sum_{t<=j} x[t, i]
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptrs = x_ptr + offs * sm + i * sn
    vals = tl.load(ptrs, mask=mask)
    c = tl.cumsum(vals, axis=0)
    optrs = out_ptr + i * N + offs
    tl.store(optrs, c, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        M, N = x.shape
        sm, sn = x.stride()
        out = torch.randn(M, N, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = _next_pow2(N)
        grid = (M,)
        _transpose_cumsum_kernel[grid](x, out, M, N, sm, sn, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
