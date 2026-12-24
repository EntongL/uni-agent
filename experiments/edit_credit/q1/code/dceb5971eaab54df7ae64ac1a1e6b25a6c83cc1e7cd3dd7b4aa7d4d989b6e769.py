import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(X, Y, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N
    full_mask = m_mask[:, None] & n_mask[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=full_mask, other=0.0)
    y = tl.load(Y + offs_m[:, None] * N + offs_n[None, :], mask=full_mask, other=0.0)

    # triu with diagonal=1: keep only strictly upper triangle (col > row)
    triu_mask = offs_n[None, :] > offs_m[:, None]
    a = tl.where(triu_mask & full_mask, x, 0.0)

    ang = y.to(tl.float64)
    cosv = tl.cos(ang)
    sinv = tl.sin(ang)
    re = (a.to(tl.float64) * cosv).to(tl.float32)
    im = (a.to(tl.float64) * sinv).to(tl.float32)

    out_ptr = OUT + (offs_m[:, None] * N + offs_n[None, :]) * 2
    tl.store(out_ptr, re, mask=full_mask)
    tl.store(out_ptr + 1, im, mask=full_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.empty((M, N, 2), dtype=torch.float32, device=x.device)
        BLOCK_M = max(16, triton.next_power_of_2(M))
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_polar_kernel[grid](x, y, out, M, N, BLOCK_M, BLOCK_N)
        return out
