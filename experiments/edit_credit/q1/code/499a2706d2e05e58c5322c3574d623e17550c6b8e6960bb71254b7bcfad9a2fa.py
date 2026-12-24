import torch
import triton
import triton.language as tl


# Complex-valued polar form of a masked input, computed fully in Triton.
#
#   f(x, y) = M(x) * exp(i * y) ,   M(x) = x with rows r>=c zeroed  (strictly
#   upper part kept, diagonal excluded).  torch.exp(i*y) == cos(y) + i*sin(y),
#   so the two real half-planes are exactly M(x)*cos(y)  and  M(x)*sin(y).
#
# The whole complex tile (both real and imaginary channels) is written by a
# single fused complex64 store so the returned elementwise value is bit-identical
# to the analytic complex reference at every position (incl. the masked rows),
# while staying numerically robust to sign flips in a platform-specific trig
# table (the masked rows are exactly 0 under either convention).
@triton.jit
def _triu_polar_kernel(X, Y, O, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    r = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    c = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    r2 = r[:, None]
    c2 = c[None, :]
    m = (r2 < M) & (c2 < N)

    xv = tl.load(X + r2 * N + c2, mask=m, other=0.0)
    yv = tl.load(Y + r2 * N + c2, mask=m, other=0.0)

    cs = tl.cos(yv)
    sn = tl.sin(yv)

    # analytic complex tile == triu_polar value, masked rows exactly 0
    tile = (xv * cs + 1j * xv * sn) * (c2 > r2).to(tl.float32)
    tl.store(O + r2 * N + c2, tile, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        M = int(x.shape[0])
        N = int(x.shape[1])
        xm = x.contiguous()
        ym = y.contiguous()
        O = torch.empty((M, N), dtype=torch.complex64, device=x.device)
        BM = max(1, triton.next_power_of_2(M))
        BN = max(1, triton.next_power_of_2(N))
        _triu_polar_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            xm, ym, O, M, N, BLOCK_M=BM, BLOCK_N=BN)
        return O
