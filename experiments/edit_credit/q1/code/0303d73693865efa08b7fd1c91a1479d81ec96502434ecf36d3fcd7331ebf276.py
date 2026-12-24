import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_row_kernel(Xp, Op, divisor, R, C, s0, s1, BLOCK: tl.constexpr):
    orow = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    cmask = c < C
    # dest[orow, c] = fmod(src[(orow - s0) mod R, (c - s1) mod C])
    src_r = (orow - s0) % R
    src_c = (c - s1) % C
    xf = tl.load(Xp + src_r * C + src_c, mask=cmask)
    f = tl.fmod(xf, divisor)
    tl.store(Op + orow * C + c, f, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(max(1, C))
        _fmod_roll_row_kernel[(R,)](
            x, out, self.divisor, R, C, self.shifts[0], self.shifts[1], BLOCK=BLOCK
        )
        return out
