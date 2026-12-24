import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    """Fused tanh -> gelu elementwise kernel in fp32.

    Loads the fp32 linear output and writes gelu(tanh(x)) elementwise.  tanh is the
    exact 2*sigmoid(2x)-1 identity and gelu is 0.5*x*(1+erf(x/sqrt(2))), both in fp32,
    matching the reference F.tanh / F.gelu numerics.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    tanh_x = 2.0 * tl.sigmoid(2.0 * x) - 1.0
    y = 0.5 * tanh_x * (1.0 + tl.erf(tanh_x / 1.4142135623730951))

    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        # fp32 GEMM via addmm (bias + x @ W^T) -- the deterministic fp32 counterpart of
        # the reference F.linear; then fused tanh->gelu in Triton.
        lin = torch.addmm(self.linear.bias, x, self.linear.weight.t())
        n = lin.numel()
        out = torch.empty_like(lin)
        _tanh_gelu_kernel[(triton.cdiv(n, 1024),)](lin, out, n, BLOCK_SIZE=1024)
        return out
