import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(X, Y, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x_ptrs = X + row * N + cols
    x = tl.load(x_ptrs, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    r = e / s
    y_ptrs = Y + row * N + cols
    tl.store(y_ptrs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[-1]
        M = 1
        for d in shape[:-1]:
            M = M * d
        x2 = x.reshape(M, N)
        y2 = torch.empty_like(x2)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_dim1_kernel[grid](x2, y2, N, BLOCK_N=BLOCK_N)
        y = y2.reshape(shape)
        return y
