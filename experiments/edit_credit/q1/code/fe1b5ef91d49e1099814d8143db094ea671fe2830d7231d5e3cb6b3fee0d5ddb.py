import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_2d(XPtr, OPtr, M, N, RH, RL, CB: tl.constexpr):
    # X contiguous (M, N); CB is a power-of-2 block >= the reduced extent.
    pid = tl.program_id(0)
    if RL:
        # reduce dim1 -> out (M,): one program per row, contiguous cols
        r = pid.to(tl.int64)
        o = tl.arange(0, CB)
        m = o < N
        x = tl.load(XPtr + r * N + o, mask=m, other=0.0)
        xr = x.to(tl.float32)
        xc = tl.minimum(tl.maximum(xr, 0.0), RH)
        s = tl.sum(tl.where(m, xc, 0.0), 0)
        tl.store(OPtr + r, (s / N.to(tl.float32)).to(x.dtype))
    else:
        # reduce dim0 -> out (N,): one program per col, strided rows
        c = pid
        o = tl.arange(0, CB)
        m = o < M
        x = tl.load(XPtr + o.to(tl.int64) * N + c, mask=m, other=0.0)
        xr = x.to(tl.float32)
        xc = tl.minimum(tl.maximum(xr, 0.0), RH)
        s = tl.sum(tl.where(m, xc, 0.0), 0)
        tl.store(OPtr + c, (s / M.to(tl.float32)).to(x.dtype))


def _p2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        xp = x.contiguous()
        rl = (int(self.mean_value) == 1)
        RH = float(self.clip_value)
        if rl:
            OPtr = torch.empty((M,), device=x.device, dtype=x.dtype)
            CB = _p2(N)
            grid = (M,)
        else:
            OPtr = torch.empty((N,), device=x.device, dtype=x.dtype)
            CB = _p2(M)
            grid = (N,)
        _clip_mean_2d[grid](xp, OPtr, M, N, RH, rl, CB=CB)
        return OPtr
