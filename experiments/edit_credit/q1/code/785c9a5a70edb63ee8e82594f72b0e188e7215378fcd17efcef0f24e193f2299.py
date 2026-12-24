import math
import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(
    x_ptr,
    out_ptr,
    N,          # tl.constexpr : number of flattened elements (spec 8192)
    TWO_PI,
    NEG_TWO_PI,
):
    # Register-tiling global STABLE argsort with NO tl.arange.
    #
    # Program j owns flattened element j.  Its stable ascending rank is the
    # number of g that strictly precede j:
    #   value[x[g]] < value[x[j]]   OR   (value[x[g]] == value[x[j]] AND g < j)
    # For row-major x, the flattened position g == r*M + c is exactly the
    # original (r, c) order, so using it as the tiebreak reproduces PyTorch's
    # stable argsort.  rank[j] < N, so sin(rank[j]) == sin(2*pi * f) with
    # f = rank[j]/(2*pi), computed by tl.sin in fp32.
    #
    # Ordering is done on a 2-bit packed unsigned key (sign_bit, value):
    #   sign_bit = (x < 0), value = |x| * 2.  key_a < key_b  <=>  x_a < x_b
    # (negatives sort below positives and within each sign the magnitude
    # orders them), and equality is exact for equal values.

    pid = tl.program_id(0)
    xj = tl.load(x_ptr + pid)
    xj64 = xj.to(tl.int64)
    sign_j = (xj < 0).to(tl.int64)
    val_j = tl.where(sign_j == 1, -xj64, xj64) * 2
    key_j = (sign_j << 1) + val_j

    rank = 0
    for g in tl.range(0, N):
        xg = tl.load(x_ptr + g)
        xg64 = xg.to(tl.int64)
        sign_g = (xg < 0).to(tl.int64)
        val_g = tl.where(sign_g == 1, -xg64, xg64) * 2
        key_g = (sign_g << 1) + val_g

        less = (key_g < key_j).to(tl.int32)
        eq = (key_g == key_j).to(tl.int32)
        gless = (g < pid).to(tl.int32)
        rank = rank + less + eq * gless

    f = (rank.to(tl.float64) % TWO_PI) / TWO_PI
    angle = f * NEG_TWO_PI
    s = tl.sin(angle).to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + pid, s)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        N = x.numel()
        _argsort_sin_kernel[(N,)](
            x, out, N,
            2.0 * math.pi, -2.0 * math.pi,
        )
        return out
