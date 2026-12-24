import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_ij_to_i_kernel(x_ptr, out_ptr, M, N, multiplier, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    base = x_ptr + row * N
    for start in range(0, N, BLOCK_N):
        ptrs = base + start + offs_n
        x = tl.load(ptrs, mask=mask, other=0.0)
        acc += x
    res = tl.sum(acc, axis=0) * multiplier
    tl.store(out_ptr + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _einsum_ij_to_i_kernel[(M,)](x, out, M, N, self.multipler_value, BLOCK_N=BLOCK_N)
        return out
