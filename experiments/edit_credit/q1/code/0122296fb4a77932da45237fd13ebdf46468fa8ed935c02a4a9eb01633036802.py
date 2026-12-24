import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_trunc_corr(src, divisor):
    # truncation-semantic fmod matching torch.fmod / IEEE fmodf sign-of-dividend.
    qf = src / divisor
    q = tl.where(src >= 0.0, tl.floor(qf), tl.ceil(qf))
    val = src - q * divisor
    # Robust one-step correction in case reciprocal-based div made q off by 1.
    val = tl.where(val >= divisor, val - divisor, val)
    val = tl.where(val <= -divisor, val + divisor, val)
    return val


@triton.jit
def _fmod_roll_kernel(xp, yp, divisor, M, N, pos0, pos1, total,
                      BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    i0 = offs // N
    i1 = offs % N
    # All-non-negative index math: src = (out - shift) mod L == (out + L - pos) % L,
    # pos = shift mod L in [0, L). Avoids any negative-modulo hazard on the backend.
    src_i0 = (i0 + M - pos0) % M
    src_i1 = (i1 + N - pos1) % N
    src = tl.load(xp + src_i0 * N + src_i1, mask=mask)
    val = _fmod_trunc_corr(src, divisor)
    tl.store(yp + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = float(divisor)
        self.shifts = (int(shifts[0]), int(shifts[1]))

    def forward(self, x):
        if not x.is_contiguous():
            x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        pos0 = self.shifts[0] % M
        pos1 = self.shifts[1] % N
        out = torch.empty_like(x)
        total = M * N
        if total <= 4096:
            BS = max(16, triton.next_power_of_2(total))
            grid = (1,)
        else:
            BS = 1024
            grid = (triton.cdiv(total, BS),)
        _fmod_roll_kernel[grid](
            x, out, self.divisor, M, N, pos0, pos1, total, BLOCK_SIZE=BS,
        )
        return out
