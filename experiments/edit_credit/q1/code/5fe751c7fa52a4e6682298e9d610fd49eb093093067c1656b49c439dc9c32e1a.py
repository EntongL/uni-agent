import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_kernel(x_ptr, y_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    offs = rm[:, None] * N + rn[None, :]
    xv = tl.load(x_ptr + offs, mask=msk, other=0.0)
    yv = tl.load(y_ptr + offs, mask=msk, other=0.0)
    diff = xv - yv
    dist = tl.sqrt(tl.sum(diff * diff))
    arg = dist * 3.141592653589793
    res = tl.where(arg == 0.0, 1.0, tl.sin(arg) / arg)
    tl.store(out_ptr, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        M, N = x.shape
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        _sinc_kernel[(1,)](x, y, out, M, N, BM=BM, BN=BN)
        return out
