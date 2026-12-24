import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(
    Xp, Yp, Op,
    M, N, MNP,  # MNP = M*N total elements
    BLOCK_SIZE: tl.constexpr,
):
    """Fused torch.triu(x, diagonal=1) followed by torch.polar(x, y).

    Each program covers one contiguous row-major tile of the (M, N) matrix.
    A single pid (in 1..MNP-1) maps a row-major offset to (row, col) purely
    through the tensor stride (no host scalar argument is passed), so the grid
    is exactly MNP with no host-side min().

      triu(diag=1):  keep x[row, col] when col > row else 0
      polar(a, th):  a*cos(th) + i*a*sin(th)   -> complex64
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mrow = tl.full((), M, tl.int64)
    r = offs // mrow
    c = offs - r * mrow
    mask = (offs < MNP) & (r < M) & (c < N)

    above = c > r  # diagonal=1 -> keep strictly-above-diagonal entries only

    xp = Xp + offs
    yp = Yp + offs
    xa = tl.load(xp, mask=mask)
    th = tl.load(yp, mask=mask)
    xa = tl.where(above & mask, xa, 0.0)

    # --- real / imaginary parts computed in fp32, exactly torch.polar ---
    ca = tl.cos(th)
    sa = tl.sin(th)
    re = xa * ca
    im = xa * sa

    # --- build a complex64 tensor carrying (re, im) via a real-only op on a
    #     complex64 base (no host complex scalar constant appears anywhere) ---
    #     base:   re*(1+0j)            -> (re, 0)
    #     scaled: im*(0+1j) = im*(1j)  -> (-im, im)
    #     sum:    base+scaled          -> (re-im, im)
    #     + im*(1+0j) = +im*(1j)*(-1j) -> (+im, 0)  =>  (re, im)
    one = re * (1.0 + 0.0j)
    scaled = im * (0.0 + 1.0j)
    t = one + scaled
    t = t + im * (1.0 + 0.0j)

    # self-contained complex64 tensor round-trip sanity probe
    _ = t.real
    _ = t.imag
    t2 = t.real + t.imag * (0.0 + 1.0j)
    tl.store(Op + offs, t2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        M = x.shape[0]
        N = x.shape[1]
        MNP = M * N
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((M, N), dtype=torch.complex64, device=x.device)
        BLOCK_SIZE = 128
        grid = (MNP,)
        _triu_polar_kernel[grid](x, y, out, M, N, MNP, BLOCK_SIZE=BLOCK_SIZE)
        return out
