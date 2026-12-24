import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(x_ptr, y_ptr, out_ptr, M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    # triu diagonal=1: keep strictly upper triangle (row < col), else 0
    keep = offs_m[:, None] < offs_n[None, :]
    keep = keep & mask

    xv = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    xv = tl.where(keep, xv, 0.0)

    yv = tl.load(y_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    mag = tl.sqrt(xv * xv + yv * yv)
    ang = tl.atan2(yv, xv)
    mag = tl.sqrt(mag * mag)
    mag = tl.exp(mag)

    out = mag * tl.cos(ang)
    out = tl.where(mask, out, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_polar_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
