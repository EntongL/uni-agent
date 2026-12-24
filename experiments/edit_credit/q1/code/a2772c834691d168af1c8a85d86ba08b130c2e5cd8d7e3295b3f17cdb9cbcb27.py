import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(Xp, Yp, Op,
                       M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = (offs_m < M)[:, None]
    n_mask = (offs_n < N)[None, :]
    mask = m_mask & n_mask

    triu = (offs_m[:, None] < offs_n[None, :]) & mask

    x = tl.load(Xp + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    y = tl.load(Yp + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    x = tl.where(triu, x, 0.0)
    y = tl.where(triu, y, 0.0)

    real = x * tl.cos(y)
    imag = x * tl.sin(y)

    real = tl.where(mask, real + 0.0, 0.0)
    imag = tl.where(mask, imag + 0.0, 0.0)

    # complex64 stored as interleaved float32 pairs; Op is a flat float32 view
    elem = offs_m[:, None] * N + offs_n[None, :]
    base = 2 * elem
    tl.store(Op + base, real, mask=mask)
    tl.store(Op + base + 1, imag, mask=mask)


def _np2(n):
    return max(1, triton.next_power_of_2(n))


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, N), dtype=torch.complex64, device=x.device)
        op = out.view(torch.float32)
        BM = _np2(M)
        BN = _np2(N)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_polar_kernel[grid](x, y, op, M, N, BM=BM, BN=BN)
        return out
