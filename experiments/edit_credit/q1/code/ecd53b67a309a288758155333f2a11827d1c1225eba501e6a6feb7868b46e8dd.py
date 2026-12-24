import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_trunc(src, divisor):
    qf = src / divisor
    q = tl.where(src >= 0.0, tl.floor(qf), tl.ceil(qf))
    return src - q * divisor


@triton.jit
def _fmod_roll_kernel(xp, yp, divisor, M, N, shift0, shift1, total,
                      BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    i0 = offs // N
    i1 = offs % N
    src_i0 = (i0 - shift0) % M
    src_i1 = (i1 - shift1) % N
    src = tl.load(xp + src_i0 * N + src_i1, mask=mask)
    val = _fmod_trunc(src, divisor)
    tl.store(yp + offs, val, mask=mask)


@triton.jit
def _fmod_roll_small_kernel(xp, yp, divisor, M, N, shift0, shift1, total,
                            BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    i0 = offs // N
    i1 = offs % N
    src_i0 = (i0 - shift0) % M
    src_i1 = (i1 - shift1) % N
    src = tl.load(xp + src_i0 * N + src_i1, mask=mask)
    val = _fmod_trunc(src, divisor)
    tl.store(yp + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = float(divisor)
        self.shifts = tuple(int(s) for s in shifts)

    def forward(self, x):
        if not x.is_contiguous():
            x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        sh0 = self.shifts[0]
        sh1 = self.shifts[1]
        out = torch.empty_like(x)
        total = M * N
        if total <= 2048:
            BS = triton.next_power_of_2(max(total, 16))
            _fmod_roll_small_kernel[(1,)](
                x, out, self.divisor, M, N, sh0, sh1, total, BLOCK_SIZE=BS,
            )
        else:
            BS = 1024
            grid = (triton.cdiv(total, BS),)
            _fmod_roll_kernel[grid](
                x, out, self.divisor, M, N, sh0, sh1, total, BLOCK_SIZE=BS,
            )
        return out
