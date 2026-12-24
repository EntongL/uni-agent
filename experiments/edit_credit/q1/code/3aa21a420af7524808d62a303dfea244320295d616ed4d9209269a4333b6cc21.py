import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N * M
    mn = tl.full([1], float('inf'), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        for m0 in range(0, M, BLOCK_M):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            vals = tl.load(base + offs_n[:, None] * M + offs_m[None, :], mask=mask, other=float('inf'))
            mn = tl.minimum(mn, tl.min(vals))
    tl.store(out_ptr + row, mn * mn)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        outer = shape[0]
        flat = x.reshape(outer, -1)
        N = flat.shape[1]
        out = torch.empty(outer, device=x.device, dtype=x.dtype)
        BLOCK_N = 16
        BLOCK_M = 16
        _min_mul_kernel[(outer,)](flat, out, N, 1, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out.reshape(shape[0])
