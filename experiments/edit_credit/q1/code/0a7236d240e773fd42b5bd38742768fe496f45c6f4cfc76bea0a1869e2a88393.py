import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, N, ROWSTRIDE, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * ROWSTRIDE
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask)
    idx = offs.to(tl.float32)

    # Bitonic sort of (val, idx) pairs ascending; stable (lower index wins ties).
    for k in tl.static_range(1, 8):
        for j in tl.static_range(k - 1, -1, -1):
            jj = (1 << j)
            partner = offs ^ jj
            pv = tl.load(base + partner, mask=mask)
            pi = partner.to(tl.float32)
            # swap direction bit for this stage/phase
            swap = ((offs >> (k + j)) & 1) == 0
            # pair (vals, idx) should come before (pv, pi) when swap is False?
            # In bitonic ascending within each block: when bit (k+j) of offs is 0 -> ascending
            # We define "less" so that after merge the smaller goes to the "0" lane.
            # Standard bitonic: compare adjacent, ensure ascending if bit==0 else descending.
            less = (vals < pv) | ((vals == pv) & (idx < pi))
            # when bit (k+j)==0 -> ascending order -> smaller stays at lower offs.
            # when bit==1 -> descending -> larger at lower offs.
            want_small_first = swap
            # result: take less (vals smaller) when want_small_first else take pv
            take_v = (less == want_small_first)
            vals = tl.where(take_v, vals, pv)
            idx = tl.where(take_v, idx, pi)

    sinv = tl.sin(idx)
    tl.store(OUT + row * N + offs, sinv, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        N = shape[-1]
        M = 1
        for s in shape[:-1]:
            M *= s
        # flatten to 2D [M, N]
        x2 = x.reshape(M, N)
        out = torch.empty_like(x2)
        BLOCK_N = _next_pow2(N)
        _argsort_sin_kernel[(M,)](x2, out, N, N, BLOCK_N=BLOCK_N)
        return out.reshape(shape)
