import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_2d_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    rm = tl.arange(0, BM)
    rc = tl.arange(0, BN)
    rr = pm * BM + rm
    mr = rr < M
    base_x = X + rr[:, None] * N + rc[None, :]
    base_o = OUT + rr[:, None] * N + rc[None, :]
    excl = tl.zeros((BM, BN), tl.float32)
    for j in range(0, pm):
        rj = j * BM + rm
        mj = rj < M
        cj = tl.load(base_x + (j * BM) * N, mask=(mj[:, None]) & (rc[None, :] < N), other=0.0)
        cj = tl.cos(cj)
        excl += tl.cumsum(cj, 0)
    cur = tl.load(base_x, mask=(mr[:, None]) & (rc[None, :] < N), other=0.0)
    cur = tl.cos(cur)
    inc = excl + tl.cumsum(cur, 0)
    tl.store(base_o, inc, mask=(mr[:, None]) & (rc[None, :] < N))


def _launch(x, out, M, N, BM):
    BN = max(16, triton.next_power_of_2(N))
    _cos_cumsum_2d_kernel[(M // BM,)](x, out, M, N, BM=BM, BN=BN)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = 64 if M >= 64 else 16
        _launch(x, out, M, N, BM)
        return out
