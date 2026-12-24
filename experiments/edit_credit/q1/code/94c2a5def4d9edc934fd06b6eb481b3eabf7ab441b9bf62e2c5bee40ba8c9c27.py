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

    # torch.triu(x, diagonal=1): strictly upper triangle (col > row), rest 0.
    triu_mask = (offs_n[None, :] > offs_m[:, None]) & full_mask
    a = tl.where(triu_mask, x, 0.0)

    # torch.polar(abs=a, angle=y) = a * e^{i y}. Store interleaved re/im
    # (torch.view(-1) on a complex tensor reads them in row-major real-imag pairs).
    ang = y
    re = a * tl.cos(ang)
    im = a * tl.sin(ang)

    flat = offs_m[:, None] * N + offs_n[None, :]
    tl.store(OUT + flat * 2, re, mask=full_mask)
    tl.store(OUT + flat * 2 + 1, im, mask=full_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        re = torch.empty((M, N), dtype=torch.float32, device=x.device)
        im = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = max(16, triton.next_power_of_2(M))
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_polar_kernel[grid](x, y, re, M, N, BLOCK_M, BLOCK_N)
        # interleave re/im row-major so torch.view(-1) of this complex tensor
        # equals torch.polar(x,y).view(-1) element-wise.
        return torch.complex(re, im)
