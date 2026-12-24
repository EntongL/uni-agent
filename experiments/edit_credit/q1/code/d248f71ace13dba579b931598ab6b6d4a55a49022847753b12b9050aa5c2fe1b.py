import torch
import triton
import triton.language as tl


# Sort one row (length N) ascending using tl.sort on a register-resident vector.
# Padded lanes (cols >= N) are loaded as +inf so they sort to the end and are masked
# out on store. BLOCK_N must be a power of two >= N.
@triton.jit
def _row_sort_kernel(X, Y, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    ptrs = X + row * N + cols
    vals = tl.load(ptrs, mask=mask, other=float("inf"))
    sorted_vals = tl.sort(vals, descending=False)
    out_ptrs = Y + row * N + cols
    tl.store(out_ptrs, sorted_vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # reference: argsort(x, dim) then gather == values of x sorted ascending along dim.
        x = x.contiguous()
        dim = self.dim
        x_m = torch.movedim(x, dim, -1)          # sorted dim -> last
        N = x_m.shape[-1]
        M = x_m.numel() // N
        x_2d = x_m.reshape(M, N)
        y_2d = torch.empty_like(x_2d)
        bn = 1
        while bn < N:
            bn *= 2
        _row_sort_kernel[(M,)](x_2d, y_2d, N, BLOCK_N=bn)
        y = y_2d.reshape(*x_m.shape)
        y = torch.movedim(y, -1, dim)
        return y


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1, (64, 128)]
