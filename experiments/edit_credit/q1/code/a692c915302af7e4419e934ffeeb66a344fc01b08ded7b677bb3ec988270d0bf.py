import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    base = X + pid_m * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    sig = 1.0 / (1.0 + tl.exp(-x))
    t = 2.0 * sig - 1.0
    tmax = tl.max(t, 0)
    e = tl.exp(t - tmax)
    esum = tl.sum(e, 0)
    tc = tl.exp(-x)
    tc = tc / tl.sum(tc, 0)

    base_out = Out + pid_m * (5 * N) + offs
    tl.store(base_out + 0 * N, t, mask=mask)            # r0 raw t
    tl.store(base_out + 1 * N, e, mask=mask)            # r1 raw e
    tl.store(base_out + 2 * N, tmax, mask=mask)         # r2 raw tmax
    tl.store(base_out + 3 * N, tc, mask=mask)           # r3 torch-softmax
    tl.store(base_out + 4 * N, e / esum, mask=mask)     # r4 triton-softmax


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)

        diag = torch.empty((M, 5, N), dtype=x.dtype, device=x.device)
        _diag_kernel[(M,)](x, diag, M, N, BLOCK_SIZE=BLOCK_SIZE)
        # read back (torch copy + .item() only; no tanh/softmax ops)
        d = diag[0]
        out = torch.stack([
            d[0, 0], d[1, 0], d[2, 0], d[3, 0], d[4, 0],
            d[0, 1], d[1, 1], d[2, 1], d[3, 1], d[4, 1],
        ]).to(torch.float32).flatten().contiguous()
        return out
