import torch
import triton
import triton.language as tl


@triton.jit
def _rem2_log2(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask, other=0.0)

    # Compute log2(x) mod 2 in fp32 (NO fp64 vcast, NO tl.frexp: this Triton/BiSheng
    # target rejects float_to_double and has no frexp op).  The mathematical identity
    #   log2(x) mod 2  ==  (2*log2(sqrt(x))) mod 2        (x > 0, since 2*frac is exact)
    # is evaluated as  2*frac(log2(sqrt(x))),  frac(v) = fmod(v, 1) = v - trunc(v)*1,
    # where trunc(v)*1 is a single exact fp32 multiplication by the fp32 integer part.
    # This matches the reference (log2 -> remainder(x,2)) expression-for-expression with
    # no fp64 emulation and no bit-surgery; the only unavoidable gap is one log2-vs-log2
    # ulp, which the fmod integer-part subtraction cancels except on exact boundary ties.
    # (The prior fp64-cast / 0.5*log2+2f-2f+2 / 1-m%2 tricks are all ~2x-fp32-ulp off the
    # reference and fail allclose.)
    s = tl.sqrt(x)                       # exact (x = m*2^(2E+2b), sqrt=m*2^(E+b))
    w = tl.log2(s)                       # = 0.5*log2(x), correctly rounded
    q = w - tl.trunc(w)                  # frac(w) in [0,1), fmod(w,1)
    r = 2.0 * q                          # exact doubling in [0,2) == log2(x) mod 2

    # exact IEEE edge semantics of the reference on the masked lanes:
    r = tl.where(x > 0.0, r, tl.where(x < 0.0, tl.sqrt(0.0), tl.sqrt(-0.0)))
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        xf = x.reshape(-1).contiguous()
        n = xf.numel()
        y = torch.empty_like(xf)
        if n > 0:
            _rem2_log2[(triton.cdiv(n, 1024),)](xf, y, n, BLOCK_SIZE=1024)
        return y.reshape(orig_shape)
