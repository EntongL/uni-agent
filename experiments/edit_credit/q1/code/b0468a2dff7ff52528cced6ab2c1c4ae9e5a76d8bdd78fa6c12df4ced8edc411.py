import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clip_kernel(X, Out, MIN_VAL, MAX_VAL, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)

    # Compute acos(x) using:
    #   For x >= 0: acos(x) = 2 * atan(sqrt((1-x)/(1+x)))
    #   For x < 0:  acos(x) = pi - acos(-x)
    # atan(t) approximated by degree-12 polynomial on [0, 1]

    ax = tl.abs(x)
    # t = sqrt((1 - ax) / (1 + ax))
    # Handle ax close to 1: (1-ax)/(1+ax) -> 0, sqrt -> 0, atan(0) = 0, acos(1) = 0
    # Handle ax close to -1 (i.e. x close to -1): ax close to 1, same as above
    one_minus = 1.0 - ax
    one_plus = 1.0 + ax
    ratio = one_minus / one_plus
    t = tl.sqrt(ratio)

    # Horner's method for atan(t) polynomial (degree 12)
    # c0*t^12 + c1*t^11 + ... + c12
    c0 = -1.393594795025045e-02
    c1 = 8.361633328949655e-02
    c2 = -1.977067735068166e-01
    c3 = 1.984599122980433e-01
    c4 = 1.025425495276870e-02
    c5 = -1.757999096716124e-01
    c6 = 1.853576716470626e-02
    c7 = 1.944068659935196e-01
    c8 = 9.988577368578784e-04
    c9 = -3.334366957965161e-01
    c10 = 5.627038185246338e-06
    c11 = 9.999998702949474e-01
    c12 = 7.082188461110584e-10

    result = c0
    result = result * t + c1
    result = result * t + c2
    result = result * t + c3
    result = result * t + c4
    result = result * t + c5
    result = result * t + c6
    result = result * t + c7
    result = result * t + c8
    result = result * t + c9
    result = result * t + c10
    result = result * t + c11
    result = result * t + c12

    # atan(t) = result
    # acos(ax) = 2 * atan(t)
    acos_ax = 2.0 * result
    # acos(x) = acos(ax) if x >= 0, else pi - acos(ax)
    pi_val = 3.141592653589793
    acos_x = tl.where(x >= 0, acos_ax, pi_val - acos_ax)

    # Clip
    acos_x = tl.minimum(acos_x, MAX_VAL)
    acos_x = tl.maximum(acos_x, MIN_VAL)
    tl.store(Out + offs, acos_x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value, max_value):
        super(ModelNew, self).__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_clip_kernel[grid](x, out, self.min_value, self.max_value, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
