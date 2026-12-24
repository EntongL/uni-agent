import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_tril_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    softmax = exp / tl.sum(exp, axis=0)
    # lower triangular mask: keep where col <= row
    tril_mask = cols <= row
    result = tl.where(tril_mask & mask, softmax, 0.0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_N = triton.next_power_of_2(cols)
        _softmax_tril_kernel[(rows,)](x, out, cols, BLOCK_N=BLOCK_N)
        return out
