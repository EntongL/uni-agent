import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_reduce_mul_kernel(X, Y, M, N, SCALE, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    row_base = X + pid * N
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(row_base + offs, mask=mask, other=0.0)
        acc += vals
    res = acc * SCALE
    out_offs = tl.arange(0, BLOCK_N)
    tl.store(Y + pid * BLOCK_N + out_offs, res, mask=out_offs < N)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        scale = float(self.multipler_value)
        y = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _einsum_reduce_mul_kernel[(M,)](x, y, M, N, scale, BLOCK_N=BLOCK_N)
        return y
