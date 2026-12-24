import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(X, Out, M, N, DIV, SHIFT0, SHIFT1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total
    i = offs // N
    j = offs % N
    # torch.roll(x, shifts=s, dim=d): out[k] = x[(k - s) % n]
    src_i = (i - SHIFT0) % M
    src_j = (j - SHIFT1) % N
    src_off = src_i * N + src_j
    xv = tl.load(X + src_off, mask=mask)
    q = tl.floor(xv / DIV)
    xv = xv - q * DIV
    tl.store(Out + offs, xv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        shift0 = self.shifts[0]
        shift1 = self.shifts[1]
        out = torch.empty_like(x)
        DIV = float(self.divisor)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _fmod_roll_kernel[grid](x, out, M, N, DIV, shift0, shift1, BLOCK_SIZE=BLOCK_SIZE)
        return out
