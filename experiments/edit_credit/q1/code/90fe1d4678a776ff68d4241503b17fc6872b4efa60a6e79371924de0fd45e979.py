import torch
import triton
import triton.language as tl


@triton.jit
def _poly_acos(x):
    # even part E(y) = 1.5707963267948966192 - 0.21459880169940749184*y
    #              + 0.089826371160858415036*y^2 - 0.019014685757925556972*y^3
    #              + 0.0030098969818994989346*y^4 - 0.00030553218064597317645*y^5
    #              + 0.00021339509829327654522*y^6
    # odd part  O(y) = -0.075225988733882598008*y
    #              - 0.036561926960761235539*y^2 - 0.0077443180977832984091*y^3
    #              - 0.0013073601487694959787*y^4 - 0.00022045025619415393838*y^5
    #              - 0.000030990052148885435779*y^6
    # y = (1-|x|)/2
    a = tl.abs(x)
    y = (1.0 - a) * 0.5
    y2 = y * y
    e = (((((0.00021339509829327654522 * y2 - 0.00030553218064597317645) * y2
            + 0.0030098969818994989346) * y2 - 0.019014685757925556972) * y2
         + 0.089826371160858415036) * y2 - 0.21459880169940749184) * y
    e = 1.5707963267948966192 + e
    o = (((((-0.000030990052148885435779 * y2 - 0.00022045025619415393838) * y2
            - 0.0013073601487694959787) * y2 - 0.0077443180977832984091) * y2
         - 0.036561926960761235539) * y2 - 0.075225988733882598008) * y2
    return tl.where(x >= 0.0, e + o, -e + 3.141592653589793115997963458 + o)


@triton.jit
def _acos_clamp_min_kernel(X, Out, MIN_VALUE, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    y = _poly_acos(xc)
    y = tl.maximum(y, MIN_VALUE)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
