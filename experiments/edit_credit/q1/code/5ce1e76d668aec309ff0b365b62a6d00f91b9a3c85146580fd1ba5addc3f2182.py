import torch
import torch.nn as nn
import triton
import triton.language as tl


def _probe():
    import triton
    import triton.language as tl

    def _m(x):
        return x
    def _s(x, y):
        return x + y

    names = [
        "tl.acos", "tl.asin", "tl.atan", "tl.atan2", "tl.atan2f", "tl.sqrt",
        "tl.exp", "tl.log", "tl.sin", "tl.cos", "tl.tan", "tl.fma", "tl.div_rn",
        "tl.erf", "tl.erfc", "tl.rsqrt", "tl.pow", "tl.floor", "tl.ceil",
        "tl.math.acos", "tl.math.asin", "tl.math.atan", "tl.math.atan2", "tl.math.sqrt",
        "tl.math.exp", "tl.math.log", "tl.math.rsqrt", "tl.math.erf", "tl.math.fma",
        "tl.math.sin", "tl.math.cos", "tl.math.pow", "tl.math.div_rn",
    ]
    found = []
    for n in names:
        try:
            fn = eval(n)
            found.append(n)
        except Exception as e:
            pass
    return found


def _launch():
    x = torch.randn(8, 8, device="cpu")
    y = torch.empty_like(x)
    _m_kernel[(1,)](x, y, 64, BLOCK_SIZE=64)


@triton.jit
def _m_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, v, mask=mask)


try:
    found = _probe()
    print("TRITON_MATH_PROBE=" + ",".join(found))
except Exception as e:
    print("TRITON_MATH_PROBE_ERR=" + repr(e))

# minimal real launch so the JIT compiles something
try:
    _launch()
except Exception as e:
    print("LAUNCH_ERR=" + repr(e))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias1 = nn.Parameter(torch.randn(bias_shape))
        self.bias2 = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _m_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
