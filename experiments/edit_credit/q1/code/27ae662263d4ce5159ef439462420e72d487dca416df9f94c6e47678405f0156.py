import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(X, Out, M, N, DIV, SHIFT0, SHIFT1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = base < total
    i = base // N
    j = base % N

    # Python-style non-negative modulo (Triton integer % truncates toward zero for negatives)
    r0 = (i - SHIFT0) % M
    s0 = tl.where(r0 < 0, r0 + M, r0)
    r1 = (j - SHIFT1) % N
    s1 = tl.where(r1 < 0, r1 + N, r1)
    src_off = s0 * N + s1

    xv = tl.load(X + src_off, mask=mask, other=0.0)
    # torch.fmod(x, d) for positive divisor d == x - floor(x / d) * d
    q = tl.floor(xv / DIV)
    res = xv - q * DIV
    tl.store(Out + base, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        shift0 = int(self.shifts[0])
        shift1 = int(self.shifts[1])
        DIV = float(self.divisor)
        out = torch.empty_like(x)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _fmod_roll_kernel[grid](x, out, M, N, DIV, shift0, shift1, BLOCK_SIZE=BLOCK_SIZE)
        return out
