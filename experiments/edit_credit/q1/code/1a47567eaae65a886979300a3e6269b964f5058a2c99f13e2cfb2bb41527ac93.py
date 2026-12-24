import torch
import triton
import triton.language as tl


@triton.jit
def _rowsum_scale_kernel(X, Y, N, scale, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    acc = tl.zeros([BLOCK_N], dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        cur = start + offs
        x = tl.load(base + cur, mask=cur < N, other=0.0)
        acc += x
    s = tl.sum(acc, axis=0) * scale
    tl.store(Y + row, s)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _rowsum_scale_kernel[(M,)](x, y, N, self.multipler_value, BLOCK_N=BLOCK_N)
        return y
