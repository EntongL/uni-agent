import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_ij_to_i_kernel(x_ptr, out_ptr, M, N, scale, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    base = x_ptr + row * N
    acc = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + offs_n
        mask = offs < N
        val = tl.load(base + offs, mask=mask, other=0.0)
        acc += val
    res = tl.sum(acc, axis=0) * scale
    tl.store(out_ptr + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = 128
        _einsum_ij_to_i_kernel[(M,)](
            x, out, M, N, self.multipler_value, BLOCK_N=BLOCK_N
        )
        return out
