import torch
import triton
import triton.language as tl


@triton.jit
def _sin_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sin(x)
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)

    # For s > 0.7: acos(s) = 2*asin(sqrt((1-s)/2)), y < 0.387, series converges fast
    # For s < -0.7: acos(s) = pi - acos(-s), and -s > 0.7, use series on -s
    # For |s| <= 0.7: bisection with tl.cos (well-conditioned)

    # Series path: compute acos for positive argument using asin series
    # acos_pos(t) = 2*asin(sqrt((1-t)/2)) for t in [0.7, 1]
    # y = sqrt((1-t)/2), asin(y) = y*(1 + y2/6 + 3y2^2/40 + 5y2^3/112 + 35y2^4/1152 + ...)

    # For s > 0.7:
    y_pos = tl.sqrt((1.0 - s) * 0.5)
    y2_pos = y_pos * y_pos
    asin_pos = y_pos * (1.0 + y2_pos * (0.16666666666666666
                                       + y2_pos * (0.075
                                                   + y2_pos * (0.04464285714285714
                                                               + y2_pos * (0.03038194444444444
                                                                           + y2_pos * (0.02237215909090909
                                                                                       + y2_pos * 0.017352764387755102))))))
    acos_pos = 2.0 * asin_pos

    # For s < -0.7: acos(s) = pi - acos(-s)
    y_neg = tl.sqrt((1.0 + s) * 0.5)
    y2_neg = y_neg * y_neg
    asin_neg = y_neg * (1.0 + y2_neg * (0.16666666666666666
                                        + y2_neg * (0.075
                                                    + y2_neg * (0.04464285714285714
                                                                + y2_neg * (0.03038194444444444
                                                                            + y2_neg * (0.02237215909090909
                                                                                        + y2_neg * 0.017352764387755102))))))
    acos_neg = 3.141592653589793 - 2.0 * asin_neg

    # Bisection for |s| <= 0.7
    lo = tl.zeros([BLOCK], dtype=x.dtype)
    hi = tl.full([BLOCK], 3.141592653589793, dtype=x.dtype)
    for _ in tl.static_range(30):
        mid = (lo + hi) * 0.5
        c = tl.cos(mid)
        lo = tl.where(c > s, mid, lo)
        hi = tl.where(c > s, hi, mid)
    acos_mid = (lo + hi) * 0.5

    # Select based on s range
    theta = tl.where(s > 0.7, acos_pos,
            tl.where(s < -0.7, acos_neg, acos_mid))
    tl.store(out_ptr + offs, theta, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sin_acos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
