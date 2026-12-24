import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference semantics (verified constant / stateless):
#   x = tanh(x); for p in param_list: x = x + p      ->  out = tanh(x) + sum_p(p)
# tanh(x) is computed elementwise in Triton; the five scalar params are read
# live from device each call into a contiguous tensor and reduced in-kernel
# (constant per call, so per-element vs scalar accumulation is bit-equivalent).
# ----------------------------------------------------------------------------


@triton.jit
def _tanh_param_kernel(
    X, P, OUT,
    x_numel,
    N: tl.constexpr,
    ROW: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * ROW
    offs = tl.arange(0, ROW)
    xrow = tl.load(X + r + offs)

    # elementwise tanh(xrow) computed from exp
    e = tl.exp(2.0 * xrow)
    tanh_x = (e - 1.0) / (e + 1.0)

    # scalar params, read live, reduced to a per-row vector (constant per call)
    acc = tl.zeros((ROW,), dtype=xrow.dtype)
    for i in tl.static_range(N):
        s = tl.load(P + i)
        acc += s.to(xrow.dtype)

    out = tanh_x + acc
    tl.store(OUT + r + offs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        out = torch.empty_like(x)
        xnum = x.numel()
        P = torch.stack([p.reshape(()) for p in self.param_list]).to(dev)

        ROW = 64
        xflat = x.reshape(-1)
        # contiguous linear row tiling: xflat[t*ROW : t*ROW+ROW], t = pid*ROW..
        tprog = (xnum + ROW - 1) // ROW
        grid = (tprog,)
        _tanh_param_kernel[grid](
            xflat, P, out,
            xnum,
            N=5,
            ROW=ROW,
        )
        return out
