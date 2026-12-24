import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, N, M, BLOCK_SIZE: tl.constexpr, M_pow2: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.arange(0, BLOCK_SIZE)
    m = tl.arange(0, M_pow2)
    mask_n = n < N
    mask_m = m < M
    mask2 = mask_n[:, None] & mask_m[None, :]
    base = pid.to(tl.int64) * N
    ptr = X + (base + n)[:, None] * M + m[None, :]
    x = tl.load(ptr, mask=mask2, other=0.0)
    lx = tl.log(x)
    cs = tl.cumsum(lx, axis=0)
    tl.store(Y + (base + n)[:, None] * M + m[None, :], cs, mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.numel() // N
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        M_pow2 = triton.next_power_of_2(max(M, 1))
        _log_cumsum_kernel[(M,)](x, y, N, M, BLOCK_SIZE, M_pow2)
        return y
