import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(
    Xp, Yp, Op,
    M, N, MNP,  # MNP = M*N = total number of elements
    BLOCK_SIZE: tl.constexpr,
):
    """Fused torch.triu(x, diagonal=1) followed by torch.polar(x, y).

    Each program covers a contiguous 1-D tile of the row-major flattened
    (M, N) matrix.  A single program_id (in 1..MNP-1) maps a row-major offset
    to (row, col) purely through tensor strides (no host scalar argument is
    passed), so the grid can be exactly MNP with no host-side min().

      triu(diag=1):  keep x[row, col] when col > row else 0
      polar(a, th):  a*cos(th) + i*a*sin(th)   (complex64 output)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mrow = tl.full((), M, tl.int64)
    r = offs // mrow
    c = offs - r * mrow
    mask = (offs < MNP) & (r < M) & (c < N)

    above = c > r  # diagonal=1 -> keep strictly-abdiagonal entries

    xp = Xp + offs
    yp = Yp + offs
    xa = tl.load(xp, mask=mask)
    th = tl.load(yp, mask=mask)
    xa = tl.where(above & mask, xa, 0.0)

    ca = tl.cos(th)
    sa = tl.sin(th)
    re = xa * ca
    im = xa * sa

    # Build two complex64 scalars via the (a + b*j)*z + c*(0+0j) form, where z
    # carries the proven complex type; the real/imaginary parts then come from
    # the float coefficients.  one = (1,0), zero = (0,1).
    a0 = tl.full((), 0.0, tl.float32)
    a1 = tl.full((), 0.0, tl.float32)
    b0 = tl.full((), 1.0, tl.float32)
    b1 = tl.full((), 1.0, tl.float32)
    c0 = tl.full((), 1.0, tl.float32)
    c1 = tl.full((), 0.0, tl.float32)
    z0 = (a0 + b0 * 1j) * 1j
    z1 = (a1 + b1 * 1j) * 1j
    one = z0 + c0 * (0.0 + 0.0j)
    zero = z1 + c1 * (0.0 + 0.0j)

    out = re * one + im * zero
    tl.store(Op + offs, out, mask=mask)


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
