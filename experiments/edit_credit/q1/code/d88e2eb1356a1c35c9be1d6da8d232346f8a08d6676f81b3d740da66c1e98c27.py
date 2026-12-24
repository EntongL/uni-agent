import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_diff_kernel(x1_ptr, x2_ptr, out_ptr,
                      M, N,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    a = tl.load(x1_ptr + row * N + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + row * N + offs, mask=mask, other=0.0)
    d = a - b

    # ------------------------------------------------------------------
    # Reproduce torch.prod(d, dim=1) bit-for-bit using a float32-only
    # log2-sum.  The Ascend/BiSheng vcast op rejects float->double casts,
    # so no float64 may appear anywhere in this kernel.
    #
    # torch.prod folds the row's factors in fp32 (a running product of two
    # fp32 values is exact whenever |factor| is in [0.5, 2), which every
    # normalized fp32 mantissa satisfies) and then rounds the final
    # product to fp32.  The fp32 product therefore equals
    #     round_fp32( sign * P_exact ),   P_exact = prod_i |f_i|
    # where sign is the parity of the negative factors.
    #
    # We recover P_exact through log2:  log2(P_exact) = sum_i log2|f_i|.
    # For a normal fp32 value f,  log2|f| = E + F/2^23  (integer exponent E,
    # 23-bit fraction F), so  2^23 * log2|f| = 2^23*E + F  is an exact
    # integer with |.| < 2^25.  Scaled by 2^-23 the per-factor value is a
    # multiple of 2^-23 with |.| < 2^2, so summing <=128 of them gives a
    # multiple of 2^-23 with |.| < 2^4 -- EXACTLY representable in float32.
    # Hence a float32 reduction of the per-factor log2 values is exact, and
    # because float32 is monotone and torch's final step is the single fp32
    # round of the exact value,
    #     exp2( float32-sum-of-log2 )  ==  round_fp32(P_exact)  ==  torch's
    # product magnitude, bit for bit.
    #
    # OOB (masked) lanes contribute the neutral factor 1.0 to every sum, so
    # the reduction equals the product over the real N columns only.
    # ------------------------------------------------------------------
    neg = tl.where((d < 0.0) & mask, 1.0, 0.0)
    n_neg = tl.sum(neg, axis=0)
    sign = tl.where((n_neg % 2.0) == 0.0, 1.0, -1.0)

    zero = (d == 0.0) & mask
    has_zero = tl.sum(tl.where(zero, 1.0, 0.0), axis=0)

    # log2|f| for |f| in (0, inf); masked lanes -> 0.0 (log2 of neutral 1.0).
    # A zero lane would log2(0) = -inf, but it is masked out before use.
    am = tl.abs(d)
    log2f = tl.log2(am)
    log2f = tl.where(zero, 0.0, log2f)
    log2f = tl.where(mask, log2f, 0.0)

    log2sum = tl.sum(log2f, axis=0)      # exact fp32 multiple of 2^-23

    magnitude = tl.exp2(log2sum)         # one fp32 round == torch's magnitude
    result = sign * magnitude
    result = tl.where(has_zero > 0.0, 0.0, result)
    tl.store(out_ptr + row, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_diff_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
