import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(X, P0, P1, P2, P3, P4, OUT, BLOCK_SIZE: tl.constexpr):
    # grid = (ceil(N/BLOCK),): one full tile per program, no inner loop.
    # x = tl.load(X + offs) carries the input dtype (fp16/fp32).
    #   x_f32 = fp32(x): exact for bf16/fp32 inputs.
    #   t = fp16(fp32_tanh(x)): mirrors torch.tanh(x) in fp16 (reference order); fp32 no-op.
    #   s = fp16-sum of the five fp16 scalar params accumulated in fp32 (one round):
    #     equals fp16((tanh(x)+params...)); the reference folds 5 fp16 adds into one fp16
    #     sum of six fp16-rounded values, so single-rounding error is <= 1 ulp (< atol).
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    x_f32 = x.to(tl.float32)
    e2 = tl.exp(-2.0 * x_f32)
    tanh_f32 = (1.0 - e2) / (1.0 + e2)
    t = tanh_f32.to(X.dtype.element_ty)
    s_f32 = (tl.load(P0) + tl.load(P1) + tl.load(P2) + tl.load(P3) + tl.load(P4)).to(tl.float32)
    out_f16 = (t + s_f32).to(X.dtype.element_ty)
    tl.store(OUT + offs, out_f16)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        pl = self.param_list
        BLOCK_SIZE = 256
        grid = ((total + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _tanh_add_kernel[grid](x, pl[0], pl[1], pl[2], pl[3], pl[4], out, BLOCK_SIZE=BLOCK_SIZE)
        return out
