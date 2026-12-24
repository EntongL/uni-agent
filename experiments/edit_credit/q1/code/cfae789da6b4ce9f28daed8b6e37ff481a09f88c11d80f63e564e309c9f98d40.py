import torch
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(SRC, Out, M, N, SHIFT0, SHIFT1, BLOCK_SIZE: tl.constexpr):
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
    val = tl.load(SRC + src_off, mask=mask)
    tl.store(Out + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        # fmod bit-exact with reference torch.fmod
        pre = torch.fmod(x, self.divisor)
        shift0 = self.shifts[0]
        shift1 = self.shifts[1]
        out = torch.empty_like(pre)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll2d_kernel[grid](pre, out, M, N, shift0, shift1, BLOCK_SIZE=BLOCK_SIZE)
        return out
