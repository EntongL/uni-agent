import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(X_ptr, Y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x_ptr = X_ptr + row * N + cols
    x = tl.load(x_ptr, mask=mask)
    # mask out-of-bounds with -inf so exp -> 0
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, 0)
    # handle all -inf row (shouldn't happen for finite inputs)
    x_max = tl.where(x_max == float('-inf'), 0.0, x_max)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, 0)
    out = e / e_sum
    y_ptr = Y_ptr + row * N + cols
    tl.store(y_ptr, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_dim1_kernel[(M,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
