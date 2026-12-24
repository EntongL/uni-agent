import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_tril_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom
    # lower triangular mask: keep where col <= row
    tri = cols <= row
    result = tl.where(tri, softmax, 0.0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_tril_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
