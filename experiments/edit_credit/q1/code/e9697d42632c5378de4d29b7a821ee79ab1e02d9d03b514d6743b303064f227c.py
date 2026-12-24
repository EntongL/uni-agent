import torch
import triton
import triton.language as tl


@triton.jit
def _trans_cumsum_2d_kernel(x_ptr, out_ptr, M, N,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_j = pid
    offs_k = tl.arange(0, BLOCK_SIZE)
    mask = offs_k < N
    base = x_ptr + offs_k * M + offs_j
    x = tl.load(base, mask=mask)
    c = tl.cumsum(x, 0)
    obase = out_ptr + offs_j * N + offs_k
    tl.store(obase, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _trans_cumsum_2d_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
