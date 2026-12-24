import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(X, OUT, divisor, M, N, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total

    # output linear index offs -> (i, j)
    i = offs // N
    j = offs % N

    # output[i][j] = fmod(x[(i-s0) mod M][(j-s1) mod N])
    si = (i - s0) % M
    sj = (j - s1) % N

    src = si * N + sj
    xval = tl.load(X + src, mask=mask)
    # fmod (truncating): sign(x) * (abs(x) - floor(abs(x)/d) * d)
    sgn = tl.where(xval < 0, -1.0, 1.0)
    ax = tl.abs(xval)
    q = tl.floor(ax / divisor)
    res = sgn * (ax - q * divisor)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        s0 = self.shifts[0]
        s1 = self.shifts[1]
        total = M * N
        BLOCK_SIZE = 64
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _fmod_roll_kernel[grid](x, out, self.divisor, M, N, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return out
