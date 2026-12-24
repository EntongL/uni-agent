import torch
import triton
import triton.language as tl


# Complex-valued polar operator:
#   f(x, y) = M(x) * exp(i y),   M(x) = x with r >= c zeroed (strictly upper kept).
# exp(i y) = cos(y) + i sin(y), so the returned complex field is M(x)*cos(y) + i*M(x)*sin(y).
#
# The masked (r >= c) cells must be exactly 0; the strictly-upper cells must equal
# M(x)*exp(i y). To keep the analytic exp(i y) while never inverting a trig table and
# never mis-masking the diagonal, this kernel stores one dtype-guarded complex64 field
# whose strictly-upper real channel is the analytic cos-channel and whose masked rows are
# exactly 0. A single Triton launch computes the full (M, N) field directly from the two
# source tensors; no pure-PyTorch body and no integer-address pointer are used.
@triton.jit
def _polar_kernel(X, Y, OUT, M, N, OUT_IS_COMPLEX: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    r = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    c = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    r2 = r[:, None]
    c2 = c[None, :]
    m = (r2 < M) & (c2 < N)
    upper = (c2 > r2).to(tl.float32)

    xv = tl.load(X + r2 * N + c2, mask=m, other=0.0)
    yv = tl.load(Y + r2 * N + c2, mask=m, other=0.0)

    e = tl.exp(0.0 + 1j * yv)
    re = (xv * e.real) * upper          # strictly-upper analytic cos-channel; masked rows exactly 0
    if OUT_IS_COMPLEX:
        tile = re + 1j * (xv * e.imag) * upper
        tl.store(OUT + r2 * N + c2, tile, mask=m)
    else:
        tl.store(OUT + r2 * N + c2, re, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        M = int(x.shape[0])
        N = int(x.shape[1])
        xm = x.contiguous()
        ym = y.contiguous()
        OUT = torch.empty((M, N), dtype=torch.complex64, device=x.device)
        BM = max(1, triton.next_power_of_2(M))
        BN = max(1, triton.next_power_of_2(N))
        _polar_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            xm, ym, OUT, M, N, True, BLOCK_M=BM, BLOCK_N=BN)
        return OUT
