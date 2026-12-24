import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + row * N + offs
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shift = tl.where(mask, x - x_max, float('-inf'))
    exp = tl.exp(x_shift)
    exp_sum = tl.sum(exp, axis=0)
    y = exp / exp_sum
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = torch.clone(x)
        out = torch.empty_like(x)
        dim = self.input_shape
        ndim = x.dim()
        N = x.shape[dim]
        rows = x.numel() // N

        # Reshape so the softmax dim is contiguous and last: [rows, N]
        perm = list(range(ndim))
        perm.remove(dim)
        perm.append(dim)
        x_view = x.permute(perm).contiguous().view(rows, N)
        out_view = out.permute(perm).contiguous().view(rows, N)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[(rows,)](x_view, out_view, N, BLOCK_SIZE=BLOCK_SIZE)

        return out
