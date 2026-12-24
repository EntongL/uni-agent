import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(Xp, Yp, Cp, Cp2,
                       M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    row_mask = offs_m < M
    col_mask = offs_n < N
    mask = row_mask[:, None] & col_mask[None, :]

    # triu(diagonal=1): keep only strictly upper-triangular entries
    triu_mask = (offs_m[:, None] < offs_n[None, :]) & mask

    x = tl.load(Xp + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    y = tl.load(Yp + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    x = tl.where(triu_mask, x, 0.0)

    # torch.polar(abs, angle) = abs * exp(i*angle) = abs*cos(angle) + i*abs*sin(angle)
    c = tl.cos(y)
    s = tl.sin(y)
    real = x * c
    imag = x * s

    tl.store(Cp + offs_m[:, None] * N + offs_n[None, :], real, mask=mask)
    tl.store(Cp2 + offs_m[:, None] * N + offs_n[None, :], imag, mask=mask)


def _next_pow2(n):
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
        out_real = out.real
        out_imag = out.imag

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_polar_kernel[grid](x, y, out_real, out_imag, M, N,
                                 BM=BM, BN=BN)
        return out
